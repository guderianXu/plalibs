#include <cmath>

#include "../compute/tensor_features.h"
#include "../compute/tensor_constants.h"
#include "../compute/tensor_timing.h"

namespace plamatch::tensor_detail
{
    SiftFeatures extractSift(const GrayImage& image, const SiftOptions& options, const GrayImage* mask)
    {
        const auto device = resolveDevice(options.execution);
        return extractSiftResident(upload(image, device), options, mask ? upload(*mask, device) : pm::Tensor{});
    }

    SiftFeatures extractSiftResident(const pm::Tensor& image, const SiftOptions& options, const pm::Tensor& mask)
    {
        const auto device = image.device();
        const auto width = static_cast<std::size_t>(image.size(1)), height = static_cast<std::size_t>(image.size(0));
        StageTimer timer(Stage::Pyramid);
        TensorConstants constants(device);
        auto base = gaussianBlur(image, std::sqrt(options.sigma * options.sigma - 0.25), options.execution);
        std::vector<std::vector<pm::Tensor>> pyramid;
        std::vector<pm::Tensor> oriented, identities;
        pm::Index identity = 0;
        for (int octave = 0; octave < options.maxOctaves && base.size(0) >= 16 && base.size(1) >= 16; ++octave)
        {
            timer.next(Stage::Pyramid);
            detail::checkCancelled(options.execution);
            std::vector<pm::Tensor> gaussian{base}, dog;
            for (int level = 1; level < options.intervals + 3; ++level)
            {
                const double previous = options.sigma * std::exp2(double(level - 1) / options.intervals);
                const double sigma = options.sigma * std::exp2(double(level) / options.intervals);
                gaussian.push_back(
                    gaussianBlur(gaussian.back(), std::sqrt(sigma * sigma - previous * previous), options.execution));
                dog.push_back(gaussian.back() - gaussian[gaussian.size() - 2]);
            }
            const auto volume = pm::stack(dog, 0);
            timer.next(Stage::Seeds);
            const auto seeds = seedSift(volume, options.intervals, 0.5 * options.contrastThreshold / options.intervals);
            timer.next(Stage::Refine);
            auto points = refineSift(volume, seeds, octave, options);
            timer.next(Stage::Count);
            DeviceFeatures candidates{points, indices(points.size(0), points) + identity, {}};
            identity += points.size(0);
            if (mask.defined() && points.size(0) != 0)
            {
                const auto factor = sourceFactor(points);
                candidates = take(
                    candidates,
                    compact(sampleBilinear(mask, column(points, X) * factor, column(points, Y) * factor).ne(0)));
            }
            timer.next(Stage::Orient);
            for (int level = 1; level <= options.intervals && candidates.points.size(0) != 0; ++level)
            {
                const auto rows = compact(column(candidates.points, Level).eq(level));
                if (rows.numel() == 0)
                    continue;
                const int radius =
                    static_cast<int>(std::ceil(4.5 * options.sigma * std::exp2((level + 0.5) / options.intervals)));
                auto result = orient(gaussian[level], take(candidates, rows), false, options.execution, radius);
                oriented.push_back(result.points);
                identities.push_back(result.detector);
            }
            timer.next(Stage::Pyramid);
            base = decimate(gaussian[options.intervals], 2);
            pyramid.push_back(std::move(gaussian));
        }
        timer.next(Stage::Count);
        DeviceFeatures features{pm::empty({0, Columns}, base.options()), indices(0, base), {}};
        if (!oriented.empty())
        {
            features = {pm::cat(oriented, 0), pm::cat(identities, 0), {}};
            features =
                take(features, stableOrder({features.detector, column(features.points, Bin)}, options.execution));
            auto order = stableOrder({-column(features.points, Response)}, options.execution);
            if (options.maxKeypoints != 0 && order.numel() > static_cast<pm::Index>(options.maxKeypoints))
                order = order.narrow(0, 0, static_cast<pm::Index>(options.maxKeypoints));
            features = take(features, order);
        }
        timer.next(Stage::Describe);
        features.descriptor = describeGroups(pyramid, features.points, false, options, options.execution);
        SiftFeatures result{width, height, options.rootSift, {}, {}};
        timer.next(Stage::Count);
        result.execution = deviceName(device) + " (pyramid, candidates, refine, orientation, descriptor, selection)";
        exportFeatures(features, result.keypoints, nullptr, &result.descriptors, 1, options.execution);
        result.validate();
        return result;
    }
} // namespace plamatch::tensor_detail
