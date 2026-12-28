#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>

#include "internal.h"
#include "guided_internal.h"
#include "selector.h"
#include "../compute/tensor_timing.h"
#include "../parallel_rows.h"
#if defined(PLAMATCH_HAS_PLAMATRIX)
#include "../compute/tensor_features.h"
#endif

namespace plamatch
{
    void HctFeatures::validate() const
    {
        if (width == 0 || height == 0 || keypoints.size() != descriptors.size() || keypoints.size() > 100'000'000)
        {
            throw std::invalid_argument("invalid HCT dimensions or descriptor row count");
        }
        for (std::size_t i = 0; i < keypoints.size(); ++i)
        {
            const auto& point = keypoints[i];
            if (!std::isfinite(point.x) || !std::isfinite(point.y) || point.x < 0 || point.y < 0 || point.x >= width ||
                point.y >= height || !std::isfinite(point.scale) || point.scale <= 0 ||
                !std::isfinite(point.orientation) || !std::isfinite(point.response) ||
                (point.polarity != -1 && point.polarity != 1) || point.sourceId >= keypoints.size() ||
                keypoints[point.sourceId].detectorId != point.detectorId || (descriptors[i][62] & 0xFC) != 0 ||
                descriptors[i][63] != 0)
            {
                throw std::invalid_argument("invalid HCT keypoint identity, geometry or MLDB padding");
            }
        }
    }

    std::uint32_t hammingDistance(const BinaryDescriptor& first, const BinaryDescriptor& second)
    {
        std::uint32_t result = 0;
        for (std::size_t i = 0; i < first.size(); i += sizeof(std::uint64_t))
        {
            std::uint64_t a = 0, b = 0;
            std::memcpy(&a, first.data() + i, sizeof(a));
            std::memcpy(&b, second.data() + i, sizeof(b));
            result += std::popcount(a ^ b);
        }
        return result;
    }

    BinaryDescriptor computeMldb(const GrayImage& image, float x, float y, float scale, float orientation)
    {
        image.validate();
        if (image.width < 8 || image.height < 8 || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(scale) ||
            !std::isfinite(orientation) || scale <= 0 || scale > std::min(image.width, image.height) / 4.0 || x < 0 ||
            y < 0 || x >= image.width || y >= image.height)
        {
            throw std::invalid_argument("invalid MLDB image, position, scale or orientation");
        }
        return hct_detail::make_mldb_descriptor(image, x + 0.5F, y + 0.5F, scale, orientation);
    }

    namespace
    {
        template<class F>
        void forEachFeature(std::size_t count, const ExecutionOptions& execution, detail::CpuTeam team, const F& compute)
        {
            const auto run = [&](std::size_t begin, std::size_t end)
            {
                for (auto i = begin; i < end; ++i)
                {
                    detail::checkCancelled(execution);
                    compute(i);
                }
            };
            const auto workers = std::min<std::size_t>({team.limit, std::thread::hardware_concurrency(), count / 16});
            if (workers < 2) return run(0, count);

            // Adjacent detectors often have similar scales and window costs. A
            // shared queue balances large windows without changing output order.
            const auto batch = std::clamp<std::size_t>(count / (16 * workers), 4, 64);
            std::atomic<std::size_t> next{0};
            detail::parallelCpuRows(team, workers, workers, [&](std::size_t, std::size_t, std::size_t)
            {
                for (;;)
                {
                    const auto begin = next.fetch_add(batch, std::memory_order_relaxed);
                    if (begin >= count) break;
                    run(begin, std::min(begin + batch, count));
                }
            });
        }

        std::array<float, 4> candidateGeometry(const hct_detail::Candidate& point, float source_scale)
        {
            const float factor = std::ldexp(source_scale, point.octave);
            return {(point.x - 0.5F) * factor + 0.5F, (point.y - 0.5F) * factor + 0.5F,
                    point.scale * factor, point.response};
        }
    } // namespace

    std::vector<hct_detail::Row> hct_detail::assignOrientations(std::span<const Octave> pyramid,
                                                                std::span<const Candidate> candidates,
                                                                float source_scale, const ExecutionOptions& execution,
                                                                detail::CpuTeam team)
    {
        detail::checkCancelled(execution);
        // Each detector owns a bounded list. Expand in detector and bin order only
        // after all writers have finished, including detectors with no peaks.
        std::vector<OrientationPeaks> peaks(candidates.size());
        forEachFeature(candidates.size(), execution, team, [&](std::size_t i)
        {
            const auto& p = candidates[i];
            peaks[i] = orientation_peaks(pyramid[p.octave].gaussian[p.level], p.x, p.y, p.scale);
        });
        std::size_t count = 0;
        for (const auto& item : peaks) count += item.count;
        std::vector<Row> rows;
        rows.reserve(count);
        for (std::size_t i = 0; i < candidates.size(); ++i)
        {
            detail::checkCancelled(execution);
            const auto& p = candidates[i];
            const auto geometry = candidateGeometry(p, source_scale);
            for (float angle : peaks[i])
                rows.push_back({geometry[0], geometry[1], geometry[2], p.response, angle, p.octave, p.level,
                                p.laplacian_sign, i});
        }
        return rows;
    }

    void hct_detail::describeRows(std::span<const Octave> pyramid, std::span<const Candidate> candidates,
                                  std::span<const Row> rows, HctFeatures& result, const ExecutionOptions& execution,
                                  detail::CpuTeam team)
    {
        detail::checkCancelled(execution);
        result.keypoints.resize(rows.size());
        result.descriptors.resize(rows.size());
        forEachFeature(rows.size(), execution, team, [&](std::size_t i)
        {
            const auto& row = rows[i];
            // All variants share a polarity. Look back at most nine rows in the
            // immutable selection, even when the group straddles two workers.
            auto first = i;
            while (first && rows[first - 1].detector_id == row.detector_id) --first;
            result.keypoints[i] = {row.x - 0.5, row.y - 0.5, row.scale, row.orientation, row.response,
                                   row.detector_id, first, row.laplacian_sign};
            // Use octave coordinates without a round trip through image space.
            const auto& p = candidates[row.detector_id];
            result.descriptors[i] = make_mldb_descriptor(pyramid[p.octave].gaussian[p.level],
                                                         p.x, p.y, p.scale, -row.orientation);
        });
    }

    void hct_detail::validateExtraction(std::size_t width, std::size_t height, const HctOptions& options)
    {
        if (!std::isfinite(options.contrastThreshold) || options.contrastThreshold < 0)
            throw std::invalid_argument("HCT contrastThreshold must be finite and nonnegative");
        if (width < 32 || height < 32 ||
            (options.downscale != 0 && options.downscale != 1 && options.downscale != 2 && options.downscale != 4 &&
             options.downscale != 8) ||
            options.maxKeypoints > 10'000'000)
        {
            throw std::invalid_argument("HCT requires image >=32x32, downscale 0/1/2/4/8 and bounded feature count");
        }
    }

    GuidedHctIndex hct_detail::extractLevels(const GrayImage& image, const GuidedHctOptions& options)
    {
        HctOptions settings;
        settings.execution.cancellation = options.cancellation;
        detail::checkCancelled(settings.execution);
        if (!options.seedLimit || !options.detailLimit || options.seedLimit > 10'000'000 ||
            options.detailLimit > 10'000'000)
            throw std::invalid_argument("guided HCT requires bounded, positive seed and detail quotas");
        settings.downscale = options.downscale;
        image.validate();
        validateExtraction(image.width, image.height, settings);
        const detail::CpuExtractionJob job(image.width, image.height, settings.downscale, settings.execution.cancellation);
        std::vector<Candidate> candidates;
        const auto pyramid = buildPyramid(image, settings, candidates, &job);
        const float scale = settings.downscale == 0 ? 0.5F : static_cast<float>(settings.downscale);
        candidates = spatial_select_exact(candidates, options.detailLimit, options.seedLimit,
            image.width, image.height, [scale](const Candidate& p) { return candidateGeometry(p, scale); });
        auto rows = assignOrientations(pyramid, candidates, scale, settings.execution, job.team());
        const auto xy = [](const Row& r) { return std::array<float, 4>{r.x, r.y, r.scale, r.response}; };
        rows = spatial_select_exact(rows, options.detailLimit, options.seedLimit, image.width, image.height, xy);
        std::stable_partition(rows.begin(), rows.end(), [](const Row& r) { return r.laplacian_sign < 0; });
        const auto level = [&](std::size_t response, std::size_t size)
        {
            const auto selected = spatial_select_exact(rows, response, size, image.width, image.height, xy, true);
            HctFeatures out{image.width, image.height, {}, {}};
            describeRows(pyramid, candidates, selected, out, settings.execution, job.team());
            return out;
        };
        auto seeds = level(0, options.seedLimit);
        auto expanded = level(options.detailLimit, 0);
        for (std::size_t i = 0; i < expanded.keypoints.size(); ++i)
            expanded.keypoints[i].sourceId = i;
        expanded.validate();
        return {HctIndex(std::move(seeds)), std::move(expanded)};
    }

    HctFeatures extractHct(const GrayImage& image, const HctOptions& options, const GrayImage* valid_mask)
    {
        detail::checkCancelled(options.execution);
        tensor_detail::StageTimer checks(tensor_detail::Stage::InputCheck);
        // Check both buffers before wrapping them. Tensor extraction checks pixel
        // values on the chosen device before it starts the pyramid.
        const auto validate_input = [&](const GrayImage& input)
        {
#if defined(PLAMATCH_HAS_PLAMATRIX)
            if (options.execution.execution != Execution::Cpu)
                return detail::validateGrayLayout(input);
#endif
            input.validate();
        };
        validate_input(image);
        hct_detail::validateExtraction(image.width, image.height, options);
        if (valid_mask)
        {
            validate_input(*valid_mask);
            if (valid_mask->width != image.width || valid_mask->height != image.height)
            {
                throw std::invalid_argument("HCT mask dimensions differ from image");
            }
        }
        using namespace hct_detail;
        checks.next(tensor_detail::Stage::Count);
        if (options.execution.execution != Execution::Cpu)
        {
#if defined(PLAMATCH_HAS_PLAMATRIX)
            return tensor_detail::extractHct(image, options, valid_mask);
#else
            throw std::runtime_error("PlaMatrix integration was not built: enable PLAMATCH_WITH_PLAMATRIX");
#endif
        }
        const detail::CpuExtractionJob job(image.width, image.height, options.downscale, options.execution.cancellation);
        std::vector<Candidate> candidates;
        const auto pyramid = buildPyramid(image, options, candidates, &job);
        using tensor_detail::Stage;
        tensor_detail::StageTimer timer(Stage::Selection);
        const float source_scale = options.downscale == 0 ? 0.5F : static_cast<float>(options.downscale);
        const auto candidate_geometry = [source_scale](const Candidate& point)
        { return candidateGeometry(point, source_scale); };
        const auto limit = options.maxKeypoints == 0 ? std::numeric_limits<std::size_t>::max() : options.maxKeypoints;
        if (valid_mask)
        {
            std::erase_if(candidates, [&](const Candidate& point)
            {
                const auto xy = candidate_geometry(point);
                return detail::sampleBilinear(*valid_mask, xy[0] - 0.5F, xy[1] - 0.5F) == 0;
            });
        }
        candidates = spatial_select_exact(candidates, limit, 0, image.width, image.height, candidate_geometry);
        timer.next(Stage::Orient);
        auto rows = assignOrientations(pyramid, candidates, source_scale, options.execution, job.team());
        timer.next(Stage::Selection);
        const auto geometry = [](const Row& row)
        { return std::array<float, 4>{row.x, row.y, row.scale, row.response}; };
        rows = spatial_select_exact(rows, limit, 0, image.width, image.height, geometry);
        std::stable_partition(rows.begin(), rows.end(), [](const Row& row) { return row.laplacian_sign < 0; });
        timer.next(Stage::Describe);
        HctFeatures result{image.width, image.height, {}, {}};
        describeRows(pyramid, candidates, rows, result, options.execution, job.team());
        result.validate();
        return result;
    }
} // namespace plamatch
