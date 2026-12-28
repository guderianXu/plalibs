#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "tiles.h"
#include "../cpu_features.h"
#include "../compute/tensor_timing.h"
#include "../parallel_rows.h"

namespace plamatch::sift_detail
{
    namespace
    {
        using Image = detail::GrayView;

        struct Octave
        {
            std::size_t w, h, offset, bandRows, tempRows, halo;
            TilePlan tiles;
        };

        void downsample(Image input, std::size_t first, std::span<float> target,
                        const ExecutionOptions& execution, detail::CpuTeam team)
        {
            const auto w = (input.width + 1) / 2, h = target.size() / w;
            const auto workers = std::max<std::size_t>(1, std::min<std::size_t>(
                {16, team.limit, std::thread::hardware_concurrency(), target.size() / detail::scaleSpaceGrain, h}));
            detail::parallelCpuRows(team, h, workers, [&](std::size_t, std::size_t begin, std::size_t end)
            {
                for (auto y = begin; y < end; ++y)
                {
                    detail::checkCancelled(execution);
                    const auto* src = input.gray.data() + 2 * (first + y) * input.width;
                    auto* dst = target.data() + y * w;
                    for (std::size_t x = 0; x < w; ++x) dst[x] = src[2 * x];
                }
            });
        }

        // Only levels 1..intervals are sampled by oriented features. The other
        // three slide along the image and lend their storage to later octaves.
        std::vector<Candidate> buildOctave(const Octave& layout, Image input, bool decimate, const Kernels& kernels,
                                            const SiftOptions& options, const detail::CpuExtractionJob& job,
                                            Pyramid& pyramid, tensor_detail::StageTimer& timer)
        {
            using tensor_detail::Stage;
            const auto [w, h, start, bandRows, tempRows, halo, tiles] = layout;
            const auto n = static_cast<std::size_t>(options.intervals);
            auto& workspace = *pyramid.workspace;
            auto* data = workspace.pixels.get() + start;
            auto* temp = data + n * w * h;
            std::vector<float*> planes{temp};
            for (std::size_t l = 0; l < n; ++l)
            {
                auto* p = data + l * w * h;
                planes.push_back(p);
                pyramid.layers.emplace_back(w, h, std::span<const float>(p, w * h));
            }
#if defined(PLAMATCH_X86_SIMD)
            if (tiles.workers)
            {
                auto detected = detectTiles(tiles, input, decimate, kernels, options, job.team(), data, temp);
                timer.next(Stage::Seeds);
                return mergeDetections(detected, h, n);
            }
#endif
            planes.push_back(temp + tempRows * w);
            planes.push_back(temp + 2 * tempRows * w);

            std::vector<std::size_t> written(planes.size()), needed(planes.size());
            std::vector<Image> views;
            views.reserve(planes.size());
            Detections detected(n);
            std::size_t previous = 0;
            for (std::size_t first = 0; first < h; first += bandRows)
            {
                // Four possible refinement moves of up to ten pixels plus
                // the normal border suffice on either side of the owned rows.
                const auto last = std::min(h, first + bandRows);
                const auto origin = first > halo ? first - halo : 0;
                const auto end = std::min(h, last + halo);
                needed.back() = end;
                for (auto l = planes.size() - 1; l > 0; --l)
                    needed[l - 1] = std::min(h, needed[l] + kernels[l].size() - 1);
                const auto base = [=](std::size_t l) { return l && l <= n ? 0 : origin; };
                views.clear();
                for (std::size_t l = 0; l < planes.size(); ++l)
                {
                    detail::checkCancelled(options.execution);
                    auto* p = planes[l];
                    if (base(l))
                        std::memmove(p, p + (origin - previous) * w, (written[l] - origin) * w * sizeof(float));
                    std::span<float> out(p + (written[l] - base(l)) * w, (needed[l] - written[l]) * w);
                    if (!out.empty())
                    {
                        const auto team = job.team();
                        if (!l && decimate)
                            downsample(input, written[l], out, options.execution, team);
                        else
                        {
                            const auto from = l ? base(l - 1) : 0;
                            const auto rows = l ? written[l - 1] - from : input.height;
                            const Image source = l ? Image(w, rows, {planes[l - 1], w * rows}) : input;
                            detail::gaussianBlurRows(source, kernels[l], options.execution, workspace.scratch,
                                                     out, written[l] - from, team);
                        }
                    }
                    written[l] = needed[l];
                    const auto* begin = p + (origin - base(l)) * w;
                    views.emplace_back(w, end - origin, std::span<const float>(begin, (end - origin) * w));
                }
                previous = origin;
                timer.next(Stage::Seeds);
                const auto beginY = std::max<std::size_t>(first, border), endY = std::min(last, h - border);
                if (beginY < endY)
                    detectBand({views, static_cast<int>(origin)}, beginY - origin, endY - origin, options,
                               job.team(), detected);
                timer.next(Stage::Pyramid);
            }
            timer.next(Stage::Seeds);
            return mergeDetections(detected, h, n);
        }
    } // namespace

    Pyramid buildPyramid(const GrayImage& image, const SiftOptions& options, const GrayImage* mask,
                         const detail::CpuExtractionJob& job)
    {
        using tensor_detail::Stage;
        tensor_detail::StageTimer timer(Stage::Pyramid);
        const auto levels = static_cast<std::size_t>(options.intervals);
        Kernels kernels(levels + 3);
        kernels[0] = detail::gaussianKernel(std::sqrt(options.sigma * options.sigma - 0.25));
        std::size_t halo = detectionHalo, radii = 0;
        for (std::size_t l = 1; l < kernels.size(); ++l)
        {
            const double previous = options.sigma * std::exp2(double(l - 1) / options.intervals);
            const double sigma = options.sigma * std::exp2(double(l) / options.intervals);
            kernels[l] = detail::gaussianKernel(std::sqrt(sigma * sigma - previous * previous));
            radii += kernels[l].size() - 1;
            // A sliding source must retain the full radius above the next
            // unwritten row, including the widest legal single-interval kernel.
            halo = std::max(halo, kernels[l].size() / 2);
        }

        std::vector<Octave> layout;
        std::size_t capacity = 0, offset = 0;
        for (auto w = image.width, h = image.height;
             w >= 16 && h >= 16 && layout.size() < static_cast<std::size_t>(options.maxOctaves);
             w = (w + 1) / 2, h = (h + 1) / 2)
        {
            const auto pixels = detail::checkedProduct(w, h);
            // Keep enough rows in each band to amortize the convolution
            // halos. Equal bands avoid a very short tail.
            const auto bands = pixels >= 2 * 1024 * 1024 ? (h + bandHeight - 1) / bandHeight : 1;
            const auto rows = (h + bands - 1) / bands;
            const auto temp = std::min(h, rows + 2 * halo + radii);
            auto temporary = detail::checkedProduct(w, 3 * temp);
            TilePlan tiles;
#if defined(PLAMATCH_X86_SIMD)
            tiles = planTiles(w, h, temporary, !layout.empty(), kernels);
            if (tiles.workers) temporary = tiles.space();
#endif
            const auto retained = detail::checkedProduct(pixels, levels);
            if (temporary > std::numeric_limits<std::size_t>::max() - retained)
                throw std::length_error("SIFT pyramid allocation overflow");
            const auto area = retained + temporary;
            if (area > std::numeric_limits<std::size_t>::max() / sizeof(float) - offset)
                throw std::length_error("SIFT pyramid allocation overflow");
            layout.push_back({w, h, offset, rows, temp, halo, tiles});
            capacity = std::max(capacity, offset + area);
            offset += retained;
        }

        // The tiled path validates and copies the full input in a single pass.
        if (layout.empty() || !layout.front().tiles.workers) image.validate();
        Pyramid pyramid;
        pyramid.workspace = detail::acquirePyramidWorkspace(detail::PyramidKind::Sift, capacity);
        pyramid.layers.reserve(layout.size() * levels);
        std::vector<std::vector<Candidate>> candidates(layout.size());
        std::size_t count = 0;
        for (std::size_t octave = 0; octave < layout.size(); ++octave)
        {
            const auto input = octave ? pyramid.layers.back() : Image(image);
            candidates[octave] = buildOctave(layout[octave], input, octave != 0, kernels, options, job, pyramid, timer);
            count += candidates[octave].size();
            timer.next(Stage::Pyramid);
        }
        // Allocate the final list once. With a mask the surviving fraction is unknown.
        if (!mask) pyramid.points.reserve(count);
        std::size_t id = 0;
        for (std::size_t octave = 0; octave < layout.size(); ++octave)
        {
            const auto first = octave * levels;
            const double scale = std::ldexp(1.0, static_cast<int>(octave));
            for (const auto& c : candidates[octave])
            {
                // Detector identity reflects discovery order, even for a masked-out point.
                const auto detector = id++;
                if (mask && detail::sampleBilinear(*mask, c.x * scale, c.y * scale) == 0) continue;
                pyramid.points.push_back({c, scale, detector, first + c.level - 1});
            }
        }
        return pyramid;
    }
} // namespace plamatch::sift_detail
