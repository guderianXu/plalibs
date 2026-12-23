#include <cmath>

#if __has_include(<plamatrix/tensor/ops/image_keypoints.h>)
#include <plamatrix/tensor/ops/image_keypoints.h>
#define PLAMATCH_HAS_HCT_EXTREMA
#endif

#if __has_include(<plamatrix/tensor/ops/image_descriptors.h>)
#include <plamatrix/tensor/ops/image_descriptors.h>
#define PLAMATCH_HAS_LAPLACIAN_STACK
#endif

#include "../compute/tensor_features.h"
#include "../compute/tensor_constants.h"
#include "../compute/tensor_timing.h"
#include "internal.h"

namespace plamatch::tensor_detail
{
    HctFeatures extractHct(const GrayImage& image, const HctOptions& options, const GrayImage* mask)
    {
        const auto device = resolveDevice(options.execution);
        return extractHctResident(upload(image, device), options, mask ? upload(*mask, device) : pm::Tensor{});
    }

    HctFeatures extractHctResident(const pm::Tensor& image, const HctOptions& options, const pm::Tensor& mask)
    {
        const auto device = image.device();
        const auto width = static_cast<std::size_t>(image.size(1)), height = static_cast<std::size_t>(image.size(0));
        StageTimer timer(Stage::Pyramid);
        const auto advance = [&](Stage stage)
        {
            if (stageTimes && synchronizeStages)
                image.synchronize();
            timer.next(stage);
        };
        TensorConstants constants(device);
        auto base = options.downscale == 0 ? upsampleHighest(image) : decimate(image, options.downscale);
        const float source_scale = options.downscale == 0 ? 0.5F : static_cast<float>(options.downscale);
        const float inherited = options.downscale == 0 ? 1.0F : 0.5F;
        base = gaussianBlur(base,
                            std::sqrt(double(hct_detail::kSigma0) * hct_detail::kSigma0 - inherited * inherited),
                            options.execution,
                            false);
        std::array<float, 5> sigmas{hct_detail::kSigma0};
        for (int level = 1; level < 5; ++level)
            sigmas[level] = sigmas[level - 1] * hct_detail::kScaleStep;
        std::vector<std::vector<pm::Tensor>> pyramid;
        std::vector<pm::Tensor> candidates;
        for (int octave = 0; octave < 6 && base.size(0) >= 32 && base.size(1) >= 32; ++octave)
        {
            advance(Stage::Pyramid);
            detail::checkCancelled(options.execution);
            std::vector<pm::Tensor> gaussian{base};
            for (int level = 1; level < 5; ++level)
            {
                const float sigma = sigmas[level], previous = sigmas[level - 1];
                // HCT's extrema and binary tests are sensitive to accumulation order.
                gaussian.push_back(gaussianBlur(
                    gaussian.back(), std::sqrt(sigma * sigma - previous * previous), options.execution, false));
            }
            advance(Stage::Laplacian);
            pm::Tensor volume;
#ifdef PLAMATCH_HAS_LAPLACIAN_STACK
            if (base.is_cuda() && base.dtype() == pm::kFloat32)
            {
                std::vector<float> gains;
                for (float sigma : sigmas) gains.push_back(sigma * sigma);
                volume = pm::laplacian_stack(gaussian, gains);
            }
            else
#endif
            {
                std::vector<pm::Tensor> log;
                for (int level = 0; level < 5; ++level)
                    log.push_back(laplacian(gaussian[level], sigmas[level]));
                volume = pm::stack(log, 0);
            }
            // Only the three interior scales can produce orientations or descriptors.
            gaussian.front() = pm::Tensor{};
            gaussian.back() = pm::Tensor{};
            advance(Stage::Seeds);
#ifdef PLAMATCH_HAS_HCT_EXTREMA
            if (volume.is_cuda() && volume.dtype() == pm::kFloat32)
            {
                detail::checkCancelled(options.execution);
                candidates.push_back(pm::hct_extrema(volume, octave));
            }
            else
#endif
            {
                const auto seeds = seedHct(volume, options.execution);
                advance(Stage::Refine);
                candidates.push_back(refineHct(volume, seeds, octave));
            }
            advance(Stage::Pyramid);
            if (octave + 1 < hct_detail::kOctaves && base.size(0) >= 63 && base.size(1) >= 63)
                base = decimate(gaussian[3], 2);
            else
            {
                pyramid.push_back(std::move(gaussian));
                break;
            }
            pyramid.push_back(std::move(gaussian));
        }
        advance(Stage::Selection);
        auto points = candidates.empty() ? pm::empty({0, Columns}, base.options()) : pm::cat(candidates, 0);
        if (options.contrastThreshold > 0 && points.size(0) != 0)
            points = points.index_select(0, compact(column(points, Response).ge(options.contrastThreshold)));
        if (mask.defined() && points.size(0) != 0)
        {
            const auto factor = sourceFactor(points, source_scale);
            const auto valid = sampleBilinear(mask,
                                              (column(points, X) - 0.5) * factor,
                                              (column(points, Y) - 0.5) * factor)
                                   .ne(0);
            points = points.index_select(0, compact(valid));
        }
        points = points.index_select(
            0,
            selectSpatial(
                points, options.maxKeypoints, width, height, source_scale, false, options.execution));
        DeviceFeatures features{points, indices(points.size(0), points), {}};
        advance(Stage::Orient);
        std::vector<pm::Tensor> oriented, identities;
        for (std::size_t octave = 0; octave < pyramid.size() && features.points.size(0) != 0; ++octave)
        {
            for (int level = 1; level <= 3; ++level)
            {
                const auto rows = compact(column(features.points, Octave)
                                              .eq(static_cast<pm::Index>(octave))
                                              .logical_and(column(features.points, Level).eq(level)));
                if (rows.numel() == 0)
                    continue;
                // refineHct accepts abs(scale offset)<=1. Round upward with a
                // margin for the Float32 radius calculation, retaining all votes.
                const int radius = static_cast<int>(
                    std::ceil(4.5 * double(hct_detail::kSigma0) * std::exp2((double(level) + 1) / 3) + 0.5));
                auto result = orient(pyramid[octave][level], take(features, rows), true, options.execution, radius);
                oriented.push_back(result.points);
                identities.push_back(result.detector);
            }
        }
        advance(Stage::Selection);
        if (oriented.empty())
            features = {pm::empty({0, Columns}, base.options()), indices(0, points), {}};
        else
        {
            features = {pm::cat(oriented, 0), pm::cat(identities, 0), {}};
            features =
                take(features, stableOrder({features.detector, column(features.points, Bin)}, options.execution));
            features = take(features,
                            selectSpatial(features.points,
                                          options.maxKeypoints,
                                          width,
                                          height,
                                          source_scale,
                                          true,
                                          options.execution));
            features = take(features,
                            stableOrder({column(features.points, Polarity).gt(0).to(pm::kInt64)}, options.execution));
        }
        advance(Stage::Describe);
        features.descriptor = describeGroups(pyramid, features.points, true, {}, options.execution);
        HctFeatures result{width, height, {}, {}};
        advance(Stage::Count);
        result.execution = deviceName(device) + " (pyramid, candidates, refine, orientation, mldb, selection)";
        exportFeatures(features, result.keypoints, &result.descriptors, nullptr, source_scale, options.execution);
        result.validate();
        return result;
    }
} // namespace plamatch::tensor_detail
