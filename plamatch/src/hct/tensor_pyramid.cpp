#include <cmath>

#if __has_include(<plamatrix/tensor/ops/hct_guided.h>)
#include <plamatrix/tensor/ops/hct_guided.h>
#endif

#if __has_include(<plamatrix/tensor/ops/image_keypoints.h>)
#include <plamatrix/tensor/ops/image_keypoints.h>
#define PLAMATCH_HAS_HCT_EXTREMA
#endif

#if __has_include(<plamatrix/tensor/ops/image_descriptors.h>)
#include <plamatrix/tensor/ops/image_descriptors.h>
#define PLAMATCH_HAS_LAPLACIAN_STACK
#endif

#if defined(PLAMATCH_HAS_HCT_EXTREMA) && __has_include(<plamatrix/tensor/ops/hct_pyramid.h>) && \
    __has_include(<plamatrix/tensor/ops/image_filters.h>)
#include <plamatrix/tensor/ops/hct_pyramid.h>
#include <plamatrix/tensor/ops/image_filters.h>
#define PLAMATCH_HAS_HCT_PYRAMID
#endif

#include "../compute/tensor_features.h"
#include "../compute/tensor_constants.h"
#include "../compute/tensor_timing.h"
#include "internal.h"

namespace plamatch::tensor_detail
{
    namespace
    {
        DeviceFeatures orientByLevel(const std::vector<std::vector<pm::Tensor>>& pyramid,
                                     const DeviceFeatures& features,
                                     const HctOptions& options)
        {
            std::vector<pm::Tensor> oriented, identities;
            for (std::size_t octave = 0; octave < pyramid.size(); ++octave)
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
            if (oriented.empty())
                return {pm::empty({0, Columns}, features.points.options()), indices(0, features.points), {}};
            return {pm::cat(oriented, 0), pm::cat(identities, 0), {}};
        }
    } // namespace

    HctFeatures extractHct(const GrayImage& image, const HctOptions& options, const GrayImage* mask,
                           std::size_t scaleQuota, pm::Tensor* retained)
    {
        const auto device = resolveDevice(options.execution);
        if (scaleQuota && !device.is_cpu() && !device.is_cuda())
            throw std::runtime_error("Guided HCT requires a PlaMatrix CPU or CUDA device");
#if !__has_include(<plamatrix/tensor/ops/hct_guided.h>)
        if (scaleQuota)
            throw std::runtime_error("Guided HCT requires PlaMatrix with hct_guided.h");
#endif
        const auto prepare = [&](const GrayImage& source)
        {
            StageTimer timer(Stage::InputCheck);
#if defined(PLAMATRIX_TENSOR_RANGE_API)
            // For small images a host scan is cheaper than a separate CUDA reduction.
            if (device.is_cuda() && source.gray.size() >= 256 * 256)
            {
                timer.next(Stage::Upload);
                auto pixels = upload(source, device);
                timer.next(Stage::InputCheck);
                checkPixels(pixels);
                return pixels;
            }
#endif
            source.validate();
            timer.next(Stage::Upload);
            return upload(source, device);
        };
        const auto input = prepare(image);
        const auto valid = mask ? prepare(*mask) : pm::Tensor{};
        detail::checkCancelled(options.execution);
        return extractHctResident(input, options, valid, scaleQuota, retained);
    }

    HctFeatures extractHctResident(const pm::Tensor& image, const HctOptions& options, const pm::Tensor& mask,
                                   std::size_t scaleQuota, pm::Tensor* retained)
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
        std::array<float, 5> sigmas{hct_detail::kSigma0};
        std::array<double, 5> blur{};
        blur[0] = std::sqrt(double(sigmas[0]) * sigmas[0] - inherited * inherited);
        for (int level = 1; level < 5; ++level)
        {
            const float previous = sigmas[level - 1];
            const float sigma = sigmas[level] = previous * hct_detail::kScaleStep;
            blur[level] = std::sqrt(sigma * sigma - previous * previous);
        }
#if defined(PLAMATRIX_TENSOR_FILTER_CHAIN_API)
        std::vector<std::vector<double>> filters;
        if (base.is_cuda() && base.dtype() == pm::kFloat32)
        {
            for (double sigma : blur)
            {
                const auto kernel = detail::gaussianKernel(sigma);
                filters.emplace_back(kernel.begin(), kernel.end());
            }
        }
#endif
#if defined(PLAMATCH_HAS_LAPLACIAN_STACK) || defined(PLAMATRIX_TENSOR_HCT_LAPLACIAN_API)
        std::vector<float> gains;
        for (float sigma : sigmas) gains.push_back(sigma * sigma);
#endif
        std::vector<std::vector<pm::Tensor>> pyramid;
        std::vector<pm::Tensor> candidates;
        for (int octave = 0; octave < 6 && base.size(0) >= 32 && base.size(1) >= 32; ++octave)
        {
            advance(Stage::Pyramid);
            detail::checkCancelled(options.execution);
            std::vector<pm::Tensor> gaussian;
#if defined(PLAMATRIX_TENSOR_FILTER_CHAIN_API)
            if (!filters.empty())
            {
                // The decimated source already has sigma0 in subsequent octaves.
                gaussian = pm::symmetric_filter2d_chain(base, filters);
                if (octave == 0) filters.erase(filters.begin());
                else gaussian.insert(gaussian.begin(), base);
            }
            else
#endif
            {
                gaussian.push_back(octave == 0 ? gaussianBlur(base, blur[0], options.execution, false) : base);
                for (int level = 1; level < 5; ++level)
                    gaussian.push_back(gaussianBlur(gaussian.back(), blur[level], options.execution, false));
            }
            // Only the three interior scales are sampled by orientation and MLDB.
            base = gaussian[3];
            const auto releaseEnds = [&]
            {
                gaussian.front() = pm::Tensor{};
                gaussian.back() = pm::Tensor{};
            };
#if defined(PLAMATRIX_TENSOR_HCT_LAPLACIAN_API)
            if (base.is_cuda() && base.dtype() == pm::kFloat32)
            {
                advance(Stage::LaplacianDetect);
                detail::checkCancelled(options.execution);
                candidates.push_back(pm::hct_laplacian_extrema(gaussian, gains, octave));
                releaseEnds();
            }
            else
#endif
            {
                advance(Stage::Laplacian);
                pm::Tensor volume;
#ifdef PLAMATCH_HAS_LAPLACIAN_STACK
                if (base.is_cuda() && base.dtype() == pm::kFloat32)
                {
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
                releaseEnds();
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
            }
            advance(Stage::Pyramid);
            if (octave + 1 < hct_detail::kOctaves && base.size(0) >= 63 && base.size(1) >= 63)
                base = decimate(base, 2);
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
        const auto limit = options.maxKeypoints + scaleQuota;
        const auto overLimit = [&](const pm::Tensor& rows)
        {
            return limit != 0 && static_cast<std::size_t>(rows.size(0)) > limit;
        };
        const auto select = [&](const pm::Tensor& rows, bool oriented)
        {
#if __has_include(<plamatrix/tensor/ops/hct_guided.h>)
            if (scaleQuota)
            {
                detail::checkCancelled(options.execution);
                return pm::hct_guided_spatial_indices(rows, options.maxKeypoints, scaleQuota, width, height,
                                                      source_scale, oriented);
            }
#endif
            return selectSpatial(rows, limit, width, height, source_scale, oriented, options.execution);
        };
        if (overLimit(points))
            points = points.index_select(0, select(points, false));
        DeviceFeatures features{points, indices(points.size(0), points), {}};
        advance(Stage::Orient);
        bool grouped = false;
#ifdef PLAMATCH_HAS_HCT_PYRAMID
        std::vector<pm::Tensor> planes;
        if (points.is_cuda() && points.dtype() == pm::kFloat32 && points.size(0))
        {
            for (const auto& octave : pyramid)
                planes.insert(planes.end(), octave.begin() + 1, octave.begin() + 4);
        }
        if (!planes.empty())
            features = orientHctPyramid(planes, features, options.execution);
        else
#endif
        if (points.size(0))
        {
            features = orientByLevel(pyramid, features, options);
            grouped = true;
        }
        advance(Stage::Selection);
        if (features.points.size(0))
        {
            if (grouped)
                features = take(features, stableOrder({features.detector, column(features.points, Bin)}, options.execution));
            if (overLimit(features.points))
                features = take(features, select(features.points, true));
            detail::checkCancelled(options.execution);
            const auto positive = column(features.points, Polarity).gt(0);
            // A stable two-way partition needs no comparison sort.
            features = take(features, pm::cat({compact(positive.logical_not()), compact(positive)}, 0));
        }
        advance(Stage::Describe);
#ifdef PLAMATCH_HAS_HCT_PYRAMID
        if (!planes.empty())
        {
            detail::checkCancelled(options.execution);
            features.descriptor = pm::hct_pyramid_mldb498(planes, features.points);
        }
        else
#endif
            features.descriptor = describeGroups(pyramid, features.points, true, {}, options.execution);
        HctFeatures result{width, height, {}, {}};
        advance(Stage::Export);
        result.execution = deviceName(device) + " (pyramid, candidates, refine, orientation, mldb, selection)";
        exportFeatures(features, result.keypoints, &result.descriptors, nullptr, source_scale, options.execution);
        result.validate();
        if (retained && device.is_cuda()) *retained = std::move(features.descriptor);
        return result;
    }
} // namespace plamatch::tensor_detail
