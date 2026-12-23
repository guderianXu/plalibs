#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>

#include "internal.h"
#include "selector.h"
#include "../compute/tensor_timing.h"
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
        std::vector<hct_detail::Octave> buildPyramid(const GrayImage& image, const HctOptions& options,
                                                    std::vector<hct_detail::Candidate>& candidates)
        {
            using namespace hct_detail;
            using tensor_detail::Stage;
            tensor_detail::StageTimer timer(Stage::Pyramid);
            GrayImage base =
                options.downscale == 0 ? detail::upsampleHighest(image) : detail::decimate(image, options.downscale);
            const float inherited_sigma = options.downscale == 0 ? 1.0F : 0.5F;
            std::vector<float> scratch;
            base = detail::gaussianBlur(
                base, std::sqrt(double(kSigma0) * kSigma0 - inherited_sigma * inherited_sigma), options.execution, &scratch);
            std::array<float, kGaussianLevels> sigmas{};
            sigmas[0] = kSigma0;
            for (int level = 1; level < kGaussianLevels; ++level)
            {
                sigmas[level] = sigmas[level - 1] * kScaleStep;
            }
            std::vector<Octave> pyramid;
            for (int index = 0; index < kOctaves && base.width >= 32 && base.height >= 32; ++index)
            {
                detail::checkCancelled(options.execution);
                Octave octave;
                octave.gaussian[0] = std::move(base);
                for (int level = 1; level < kGaussianLevels; ++level)
                {
                    const float sigma = sigmas[level], previous = sigmas[level - 1];
                    octave.gaussian[level] = detail::gaussianBlur(
                        octave.gaussian[level - 1], std::sqrt(sigma * sigma - previous * previous), options.execution, &scratch);
                }
                timer.next(Stage::Laplacian);
                for (int level = 0; level < kGaussianLevels; ++level)
                {
                    octave.log[level] = laplacian_response(octave.gaussian[level], sigmas[level], options.execution);
                }
                timer.next(Stage::Seeds);
                detect_candidates(octave, index, options, candidates);
                timer.next(Stage::Pyramid);
                // Later stages sample only the three interior Gaussian levels.
                octave.log = {};
                octave.gaussian.front() = {};
                octave.gaussian.back() = {};
                const auto& next = octave.gaussian[kIntervals];
                if (index + 1 < kOctaves && next.width >= 63 && next.height >= 63)
                    base = detail::decimate(next, 2);
                else
                    base = {};
                pyramid.push_back(std::move(octave));
            }
            return pyramid;
        }
    } // namespace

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

    HctFeatures extractHct(const GrayImage& image, const HctOptions& options, const GrayImage* valid_mask)
    {
        detail::checkCancelled(options.execution);
        image.validate();
        hct_detail::validateExtraction(image.width, image.height, options);
        if (valid_mask)
        {
            valid_mask->validate();
            if (valid_mask->width != image.width || valid_mask->height != image.height)
            {
                throw std::invalid_argument("HCT mask dimensions differ from image");
            }
        }
        using namespace hct_detail;
        if (options.execution.execution != Execution::Cpu)
        {
#if defined(PLAMATCH_HAS_PLAMATRIX)
            return tensor_detail::extractHct(image, options, valid_mask);
#else
            throw std::runtime_error("PlaMatrix integration was not built: enable PLAMATCH_WITH_PLAMATRIX");
#endif
        }
        std::vector<Candidate> candidates;
        const auto pyramid = buildPyramid(image, options, candidates);
        using tensor_detail::Stage;
        tensor_detail::StageTimer timer(Stage::Selection);
        const float source_scale = options.downscale == 0 ? 0.5F : static_cast<float>(options.downscale);
        const auto candidate_geometry = [source_scale](const Candidate& point)
        {
            const float factor = std::ldexp(source_scale, point.octave);
            return std::array<float, 4>{(point.x - 0.5F) * factor + 0.5F,
                                        (point.y - 0.5F) * factor + 0.5F,
                                        point.scale * factor,
                                        point.response};
        };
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
        std::vector<Row> rows;
        for (std::size_t i = 0; i < candidates.size(); ++i)
        {
            detail::checkCancelled(options.execution);
            const auto& candidate = candidates[i];
            const auto geometry = candidate_geometry(candidate);
            const auto& level = pyramid[candidate.octave].gaussian[candidate.level];
            for (const float angle : orientation_peaks(level, candidate.x, candidate.y, candidate.scale))
            {
                Row row;
                row.x = geometry[0];
                row.y = geometry[1];
                row.scale = geometry[2];
                row.response = candidate.response;
                row.orientation = angle;
                row.octave = candidate.octave;
                row.level = candidate.level;
                row.laplacian_sign = candidate.laplacian_sign;
                row.detector_id = i;
                rows.push_back(row);
            }
        }
        timer.next(Stage::Selection);
        const auto geometry = [](const Row& row)
        { return std::array<float, 4>{row.x, row.y, row.scale, row.response}; };
        rows = spatial_select_exact(rows, limit, 0, image.width, image.height, geometry);
        std::stable_partition(rows.begin(), rows.end(), [](const Row& row) { return row.laplacian_sign < 0; });
        timer.next(Stage::Describe);
        HctFeatures result{image.width, image.height, {}, {}};
        result.keypoints.reserve(rows.size());
        result.descriptors.reserve(rows.size());
        std::map<std::size_t, std::size_t> canonical;
        for (const auto& row : rows)
        {
            const auto [entry, inserted] = canonical.emplace(row.detector_id, result.keypoints.size());
            result.keypoints.push_back({row.x - 0.5,
                                        row.y - 0.5,
                                        row.scale,
                                        row.orientation,
                                        row.response,
                                        row.detector_id,
                                        entry->second,
                                        row.laplacian_sign});
            detail::checkCancelled(options.execution);
            // Preserve the original octave coordinates without a round trip through image space.
            const auto& point = candidates[row.detector_id];
            const auto& level = pyramid[point.octave].gaussian[point.level];
            result.descriptors.push_back(
                make_mldb_descriptor(level, point.x, point.y, point.scale, -row.orientation));
        }
        result.validate();
        return result;
    }
} // namespace plamatch
