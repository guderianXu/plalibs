#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "internal.h"
#include "../compute/tensor_timing.h"
#include "../parallel_rows.h"

namespace plamatch::hct_detail
{
    namespace
    {
        using Kernels = std::array<std::vector<float>, kGaussianLevels>;
        using RowCounts = std::array<std::size_t, kGaussianLevels>;

        struct Layout
        {
            std::size_t width, height, offset, split, bottomRows, topRows;
        };

        // Levels 1..3 survive for orientation and MLDB. In the shared arena,
        // levels 0 and 4 borrow space reserved for later octaves.
        struct PyramidPlan
        {
            std::array<Layout, kOctaves> octaves{};
            std::size_t count = 0, capacity = 0;

            PyramidPlan(std::size_t w, std::size_t h, const Kernels& kernels)
            {
                std::size_t halo = 0, offset = 0;
                for (int l = 1; l < kGaussianLevels; ++l) halo += kernels[l].size() - 1;
                for (; count < kOctaves && w >= 32 && h >= 32; w = (w + 1) / 2, h = (h + 1) / 2)
                {
                    // Split only large planes. A boundary must fall between
                    // pairs of response rows. Four Gaussian rows overlap for
                    // Laplacian evaluation and subpixel refinement.
                    const auto pixels = detail::checkedProduct(w, h);
                    const auto split = h >= 1536 && pixels >= 2 * 1024 * 1024 ? 2 * ((h - 3) / 4) : 0;
                    const auto top = split ? std::max(split + 4, h - split) : h;
                    const auto bottom = std::min(h, top + halo);
                    const auto area = detail::checkedProduct(w, kIntervals * h + bottom + top);
                    if (area > std::numeric_limits<std::size_t>::max() / sizeof(float) - offset)
                        throw std::length_error("HCT pyramid allocation overflow");
                    octaves[count++] = {w, h, offset, split, bottom, top};
                    capacity = std::max(capacity, offset + area);
                    offset += kIntervals * pixels;
                }
            }
        };

        void decimateRows(detail::GrayView image, std::size_t first, std::span<float> output,
                          const ExecutionOptions& execution)
        {
            const auto width = (image.width + 1) / 2;
            const auto workers = std::max<std::size_t>(1, std::min<std::size_t>(
                {16, std::thread::hardware_concurrency(), output.size() / detail::scaleSpaceGrain}));
            detail::parallelRows(output.size() / width, workers, [&](std::size_t, std::size_t begin, std::size_t end)
            {
                for (auto y = begin; y < end; ++y)
                {
                    detail::checkCancelled(execution);
                    const auto* source = image.gray.data() + 2 * (first + y) * image.width;
                    auto* target = output.data() + y * width;
                    for (std::size_t x = 0; x < width; ++x) target[x] = source[2 * x];
                }
            });
        }

        // Extend each layer only as far as the next layer's vertical taps need.
        // The two temporary planes are local to this band. Interior planes use
        // global row indices, including the halo already written by band one.
        GaussianBand fillBand(Octave& octave, const Kernels& kernels, Image input, bool decimate,
                              const ExecutionOptions& execution, std::vector<float>& scratch, RowCounts& written,
                              std::size_t first, std::size_t end)
        {
            auto& g = octave.gaussian;
            const auto w = g[1].width, h = g[1].height;
            RowCounts needed{};
            needed.back() = end;
            for (int l = kGaussianLevels - 1; l > 0; --l)
                needed[l - 1] = std::min(h, needed[l] + kernels[l].size() - 1);
            if (first)
            {
                for (int l : {0, kGaussianLevels - 1})
                {
                    auto* data = g[l].storage.get();
                    std::memmove(data, data + first * w, (written[l] - first) * w * sizeof(float));
                }
            }
            const auto origin = [=](int l) { return l == 0 || l == kGaussianLevels - 1 ? first : 0; };
            for (int l = 0; l < kGaussianLevels; ++l)
            {
                const auto count = needed[l] - written[l];
                auto output = g[l].pixels().subspan((written[l] - origin(l)) * w, count * w);
                if (l == 0 && decimate)
                    decimateRows(input, written[l], output, execution);
                else
                {
                    const auto start = l ? origin(l - 1) : 0;
                    const auto rows = l ? written[l - 1] - start : input.height;
                    const Image source = l ? Image(w, rows, g[l - 1].pixels().first(rows * w)) : input;
                    detail::gaussianBlurRows(source, kernels[l], execution, scratch, output, written[l] - start);
                }
                written[l] = needed[l];
            }
            const auto view = [&](int l) -> Image
            {
                return {w, end - first, g[l].pixels().subspan((first - origin(l)) * w, (end - first) * w)};
            };
            return {{view(0), view(1), view(2), view(3), view(4)}, int(first), int(h)};
        }
    } // namespace

    std::vector<Octave> buildPyramid(const GrayImage& image, const HctOptions& options,
                                     std::vector<Candidate>& candidates)
    {
        using tensor_detail::Stage;
        tensor_detail::StageTimer timer(Stage::Pyramid);
        std::array<float, kGaussianLevels> sigmas{};
        Kernels kernels;
        sigmas[0] = kSigma0;
        const float inherited = options.downscale == 0 ? 1.0F : 0.5F;
        kernels[0] = detail::gaussianKernel(std::sqrt(double(kSigma0) * kSigma0 - inherited * inherited));
        for (int level = 1; level < kGaussianLevels; ++level)
        {
            const float previous = sigmas[level - 1];
            const float sigma = sigmas[level] = previous * kScaleStep;
            kernels[level] = detail::gaussianKernel(std::sqrt(sigma * sigma - previous * previous));
        }
        detail::checkCancelled(options.execution);
        GrayImage scaled;
        if (options.downscale != 1)
            scaled = options.downscale == 0 ? detail::upsampleHighest(image) : detail::decimate(image, options.downscale);
        Image input(options.downscale == 1 ? image : scaled);
        const PyramidPlan plan(input.width, input.height, kernels);
#if defined(__GLIBC__) && defined(__LP64__)
        // On 64-bit glibc a medium-sized plane can be reused by malloc, but
        // one large mapping incurs a release cost on every extraction.
        // This is a measured crossover, not a required allocator setting.
        constexpr std::size_t reuseLimit = 32 * 1024 * 1024 / sizeof(float);
        const bool separate = plan.capacity >= reuseLimit && input.gray.size() < reuseLimit;
        auto arena = separate ? std::shared_ptr<float[]>{} : std::make_shared_for_overwrite<float[]>(plan.capacity);
#else
        auto arena = std::make_shared_for_overwrite<float[]>(plan.capacity);
#endif
        std::vector<float> scratch;
        std::vector<Octave> pyramid;
        pyramid.reserve(plan.count);
        std::vector<Candidate> upper;
        for (std::size_t index = 0; index < plan.count; ++index)
        {
            detail::checkCancelled(options.execution);
            const auto [w, h, offset, split, bottom, top] = plan.octaves[index];
            auto& octave = pyramid.emplace_back();
            auto& g = octave.gaussian;
#if defined(__GLIBC__) && defined(__LP64__)
            if (separate)
            {
                // Allocate the long-lived planes together, before the two temporary bands.
                for (int l = 1; l <= kIntervals; ++l)
                    g[l] = GaussianLevel(w, h);
                g.front() = GaussianLevel(w, bottom);
                g.back() = GaussianLevel(w, top);
            }
            else
#endif
            {
                const auto temporary = offset + kIntervals * w * h;
                g.front() = GaussianLevel(w, bottom, arena, temporary);
                g.back() = GaussianLevel(w, top, arena, temporary + bottom * w);
                for (int l = 1; l <= kIntervals; ++l)
                    g[l] = GaussianLevel(w, h, arena, offset + (l - 1) * w * h);
            }

            RowCounts written{};
            const auto process = [&](std::size_t first, std::size_t end)
            {
                const auto band = fillBand(octave, kernels, input, index != 0, options.execution, scratch,
                                           written, first, end);
                timer.next(Stage::LaplacianDetect);
                detectBand(band, sigmas, int(index), options, candidates, split ? upper : candidates);
                timer.next(Stage::Pyramid);
            };
            if (split) process(0, split + 4);
            process(split, h);
            if (split)
            {
                // Original order is depth, then y, then x across the whole octave.
                candidates.insert(candidates.end(), upper.begin(), upper.end());
                upper.clear();
            }
            g.front() = {};
            g.back() = {};
            input = g[kIntervals];
            scaled = {};
        }
        return pyramid;
    }
} // namespace plamatch::hct_detail
