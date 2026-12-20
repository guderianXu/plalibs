#include <algorithm>
#include <cmath>
#include <map>

#include "internal.h"
#if defined(PLAMATCH_HAS_PLAMATRIX)
#include "../compute/tensor_features.h"
#endif

namespace plamatch
{
    void SiftFeatures::validate() const
    {
        if (width == 0 || height == 0 || keypoints.size() != descriptors.size())
        {
            throw std::invalid_argument("invalid SIFT dimensions or descriptor count");
        }
        for (std::size_t i = 0; i < keypoints.size(); ++i)
        {
            const auto& point = keypoints[i];
            if (!std::isfinite(point.x) || !std::isfinite(point.y) || point.x < 0 || point.y < 0 || point.x >= width ||
                point.y >= height || !std::isfinite(point.scale) || point.scale <= 0 ||
                !std::isfinite(point.orientation) || !std::isfinite(point.response) ||
                point.sourceId >= keypoints.size() || keypoints[point.sourceId].detectorId != point.detectorId)
            {
                throw std::invalid_argument("invalid SIFT keypoint geometry or identity");
            }
            for (const auto value : descriptors[i])
            {
                if (!std::isfinite(value) || value < 0 || value > 1.00001F)
                {
                    throw std::invalid_argument("SIFT descriptors must be finite normalized nonnegative values");
                }
            }
        }
    }

    void sift_detail::validateExtraction(std::size_t width, std::size_t height, const SiftOptions& options)
    {
        if (width < 16 || height < 16 || options.intervals < 1 || options.intervals > 8 ||
            options.maxOctaves < 1 || options.maxOctaves > 16 || !std::isfinite(options.sigma) || options.sigma < 0.8 ||
            options.sigma > 4 || !std::isfinite(options.contrastThreshold) || options.contrastThreshold <= 0 ||
            options.contrastThreshold > 1 || !std::isfinite(options.edgeThreshold) || options.edgeThreshold <= 0 ||
            options.edgeThreshold > 1000 || options.maxKeypoints > 10'000'000)
        {
            throw std::invalid_argument("invalid SIFT image or scale-space parameters");
        }
    }

    SiftFeatures extractSift(const GrayImage& image, const SiftOptions& options, const GrayImage* valid_mask)
    {
        detail::checkCancelled(options.execution);
        image.validate();
        sift_detail::validateExtraction(image.width, image.height, options);
        if (valid_mask)
        {
            valid_mask->validate();
            if (valid_mask->width != image.width || valid_mask->height != image.height)
            {
                throw std::invalid_argument("SIFT mask dimensions differ from image");
            }
        }
        if (options.execution.execution != Execution::Cpu)
        {
#if defined(PLAMATCH_HAS_PLAMATRIX)
            return tensor_detail::extractSift(image, options, valid_mask);
#else
            throw std::runtime_error("PlaMatrix integration was not built: enable PLAMATCH_WITH_PLAMATRIX");
#endif
        }
        struct Feature
        {
            Keypoint point;
            SiftDescriptor descriptor;
        };
        std::vector<Feature> features;
        GrayImage base =
            detail::gaussianBlur(image, std::sqrt(options.sigma * options.sigma - 0.25), options.execution);
        std::size_t identity = 0;
        for (int octave = 0; octave < options.maxOctaves && base.width >= 16 && base.height >= 16; ++octave)
        {
            detail::checkCancelled(options.execution);
            std::vector<GrayImage> gaussian;
            gaussian.push_back(std::move(base));
            for (int level = 1; level < options.intervals + 3; ++level)
            {
                const double previous = options.sigma * std::exp2(double(level - 1) / options.intervals);
                const double sigma = options.sigma * std::exp2(double(level) / options.intervals);
                gaussian.push_back(detail::gaussianBlur(
                    gaussian.back(), std::sqrt(sigma * sigma - previous * previous), options.execution));
            }
            for (const auto& candidate : sift_detail::detect(gaussian, options))
            {
                detail::checkCancelled(options.execution);
                const double factor = std::ldexp(1.0, octave), x = candidate.x * factor, y = candidate.y * factor;
                const auto detector = identity++;
                if (valid_mask && detail::sampleBilinear(*valid_mask, x, y) == 0)
                {
                    continue;
                }
                const auto& level = gaussian[candidate.level];
                for (const auto angle : sift_detail::orientations(level, candidate))
                {
                    features.push_back({{x, y, candidate.scale * factor, angle, candidate.response, detector, 0, 1},
                                        sift_detail::describe(level, candidate, angle, options.rootSift)});
                }
            }
            base = detail::decimate(gaussian[options.intervals], 2);
        }
        std::stable_sort(features.begin(),
                         features.end(),
                         [](const Feature& a, const Feature& b) { return a.point.response > b.point.response; });
        if (options.maxKeypoints != 0 && features.size() > options.maxKeypoints)
        {
            features.resize(options.maxKeypoints);
        }
        SiftFeatures result{image.width, image.height, options.rootSift, {}, {}};
        std::map<std::size_t, std::size_t> canonical;
        for (auto& feature : features)
        {
            feature.point.sourceId = canonical.emplace(feature.point.detectorId, result.keypoints.size()).first->second;
            result.keypoints.push_back(feature.point);
            result.descriptors.push_back(feature.descriptor);
        }
        result.validate();
        return result;
    }
} // namespace plamatch
