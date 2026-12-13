#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;

        static_assert(std::is_convertible_v<Image&, ConstImageView>);
        static_assert(std::is_convertible_v<const Image&, ConstImageView>);
        static_assert(!std::is_convertible_v<Image&&, ConstImageView>);
        static_assert(!std::is_convertible_v<const Image&&, ConstImageView>);
        static_assert(!std::is_convertible_v<Image&, ImageView>);

        void equalPixels(const Image& actual, const Image& expected)
        {
            require(actual.info() == expected.info(), "Automatic output layout is incorrect");
            require(std::equal(actual.bytes().begin(), actual.bytes().end(), expected.bytes().begin()),
                    "Automatic output differs from the existing numerical operation");
        }

        template <typename Operation> void checkOutput(const Image& expected, Operation operation)
        {
            Image output;
            operation(output);
            equalPixels(output, expected);
            const auto* address = output.bytes().data();
            const auto previous_view = output.view();
            ImageMetadata metadata;
            metadata.sourcePath = "stale.raw";
            metadata.bands.resize(output.bands());
            metadata.attributes["calibration"] = "stale";
            output.setMetadata(metadata);
            operation(output);
            require(output.bytes().data() == address && previous_view.info() == output.info(),
                    "Matching automatic output must retain pixel storage and existing views");
            equalPixels(output, expected);
            require(output.metadata().sourcePath.empty() && output.metadata().bands.empty() &&
                        output.metadata().attributes.empty(),
                    "Automatic output retained stale metadata");
            output = Image({1, 1, 4, PixelType::UInt8, ColorModel::RGBA});
            operation(output);
            equalPixels(output, expected);
        }

        template <typename T> void scalarOperations()
        {
            Image source({7, 5, 3, pixelTypeOf<T>(), ColorModel::RGB});
            for (std::size_t i = 0; i < source.samples<T>().size(); ++i)
            {
                source.samples<T>()[i] = static_cast<T>(i % 97);
            }
            const Image& input = source;
            const ConstImageView borrowed = input;
            require(borrowed.row<T>(0).data() == source.samples<T>().data(), "Input conversion copied pixels");
            auto second = source.clone();
            second.at<T>(1, 1, 1) = T{12};
            checkOutput(convertTo(input, PixelType::Float32, .25, -3),
                        [&](Image& out) { convertTo(input, out, PixelType::Float32, .25, -3); });
            for (const auto mode : {ThresholdMode::Binary,
                                    ThresholdMode::BinaryInverse,
                                    ThresholdMode::Truncate,
                                    ThresholdMode::ToZero,
                                    ThresholdMode::ToZeroInverse})
            {
                checkOutput(threshold(input, 30, 80, mode), [&](Image& out) { threshold(input, out, 30, 80, mode); });
            }
            checkOutput(cvtColor(input, ColorConversion::RGBToGray),
                        [&](Image& out) { cvtColor(input, out, ColorConversion::RGBToGray); });
            checkOutput(absdiff(input, second), [&](Image& out) { absdiff(input, second, out); });
            checkOutput(addWeighted(input, second, {.alpha = .7, .beta = .3, .gamma = 2}),
                        [&](Image& out) { addWeighted(input, second, out, {.alpha = .7, .beta = .3, .gamma = 2}); });
            const std::array<double, 3> lower{10, 20, 30}, upper{70, 80, 90};
            checkOutput(inRange(input, lower, upper), [&](Image& out) { inRange(input, out, lower, upper); });
            checkOutput(normalizeMinMax(input, 0, 1, PixelType::Float64),
                        [&](Image& out) { normalizeMinMax(input, out, 0, 1, PixelType::Float64); });
            checkOutput(resize(input, {3, 2}), [&](Image& out) { resize(input, out, {3, 2}); });
            checkOutput(flip(input, FlipAxis::Both), [&](Image& out) { flip(input, out, FlipAxis::Both); });
            checkOutput(gaussianBlur(input, 5, 1.2), [&](Image& out) { gaussianBlur(input, out, 5, 1.2); });
            checkOutput(sobel(input, 1, 0), [&](Image& out) { sobel(input, out, 1, 0); });
            if constexpr (std::is_floating_point_v<T>)
            {
                checkOutput(magnitude(input, second), [&](Image& out) { magnitude(input, second, out); });
            }
            const auto roi = source.view().subview({1, 1, 4, 3});
            checkOutput(gaussianBlur(roi, 3, .8), [&](Image& out) { gaussianBlur(roi, out, 3, .8); });
            // Read-only functions also accept Image directly, without extra overloads.
            const auto bands = split(input);
            require(bands.size() == 3 && minMax(input).size() == 3 && statistics(input).size() == 3,
                    "Direct Image inputs failed for read-only operations");
            require(countNonZero(bands.front()) > 0, "Direct const Image input failed");
        }

        template <typename Exception = placv::ArgumentError, typename Operation>
        void unchanged(Image& output, Operation operation)
        {
            const auto previous = output.clone();
            const auto* address = output.bytes().data();
            throws<Exception>(operation);
            equalPixels(output, previous);
            require(output.bytes().data() == address &&
                        output.metadata().sourcePath == previous.metadata().sourcePath &&
                        output.metadata().attributes == previous.metadata().attributes,
                    "Failed automatic output changed storage or metadata");
        }

        void failureTests()
        {
            Image input({5, 3, 1, PixelType::Float32, ColorModel::Gray});
            Image other(input.info());
            Image output(input.info());
            ImageMetadata metadata;
            metadata.sourcePath = "preserve.raw";
            metadata.attributes["keep"] = "yes";
            output.setMetadata(metadata);
            std::fill(output.samples<float>().begin(), output.samples<float>().end(), 17.0f);
            // Test both reuse and layout-replacement paths on invalid parameters.
            for (bool same_layout : {true, false})
            {
                if (!same_layout)
                {
                    output = Image({2, 2, 1, PixelType::UInt16}, metadata);
                }
                unchanged(output, [&] { gaussianBlur(input, output, 4, 1); });
                unchanged(output, [&] { resize(input, output, {0, 2}); });
                unchanged(output, [&] { resize(input, output, {2, 2}, static_cast<Interpolation>(99)); });
                unchanged(output, [&] { sobel(input, output, 1, 1); });
                unchanged(output, [&] { sobel(input, output, 1, 0, {.outputType = PixelType::UInt8}); });
                unchanged(output, [&] { cvtColor(input, output, ColorConversion::RGBToGray); });
                unchanged(output, [&] { threshold(input, output, 1, 255, static_cast<ThresholdMode>(99)); });
                unchanged(output,
                          [&]
                          { convertTo(input, output, PixelType::Float64, std::numeric_limits<double>::infinity()); });
                unchanged(output, [&] { normalizeMinMax(input, output, 1, 0, PixelType::Float64); });
                unchanged(output, [&] { absdiff(input, input.view().subview({0, 0, 2, 2}), output); });
                unchanged(output, [&] { flip(input, output, static_cast<FlipAxis>(99)); });
                const std::array<double, 2> bounds{0, 1};
                unchanged(output, [&] { inRange(input, output, bounds, bounds); });
            }
            Image empty;
            unchanged(empty, [&] { gaussianBlur(input, empty, 0, 1); });
            unchanged(output, [&] { gaussianBlur(empty, output, 3, 1); });
            // Reject all borrowed source aliases before any layout replacement.
            unchanged(input, [&] { gaussianBlur(input, input, 3, 1); });
            unchanged(input, [&] { convertTo(input, input, PixelType::UInt8); });
            unchanged(input, [&] { resize(input.view().subview({1, 1, 3, 2}), input, {2, 2}); });
            unchanged(input, [&] { absdiff(other, input, input); });
            unchanged(input, [&] { magnitude(input, other, input); });
            unchanged(input, [&] { addWeighted(other, input, input, {.alpha = .5, .beta = .5}); });
            Image mask({5, 3, 1, PixelType::UInt8, ColorModel::Gray});
            std::fill(mask.samples<std::uint8_t>().begin(), mask.samples<std::uint8_t>().end(), std::uint8_t{1});
            StatisticsOptions options;
            options.mask = mask.view();
            unchanged(mask, [&] { normalizeMinMax(input, mask, 0, 1, PixelType::Float32, options); });
            options.ignoreNonFinite = false;
            input.at<float>(2, 2) = std::numeric_limits<float>::quiet_NaN();
            unchanged<placv::ComputationError>(
                output, [&] { normalizeMinMax(input, output, 0, 1, PixelType::Float64, options); });
            output = Image(input.info(), metadata);
            unchanged<placv::ComputationError>(
                output, [&] { normalizeMinMax(input, output, 0, 1, PixelType::Float32, options); });
        }
    } // namespace

    void simpleApiTests()
    {
        scalarOperations<std::uint8_t>();
        scalarOperations<std::int8_t>();
        scalarOperations<std::uint16_t>();
        scalarOperations<std::int16_t>();
        scalarOperations<std::uint32_t>();
        scalarOperations<std::int32_t>();
        scalarOperations<float>();
        scalarOperations<double>();
        failureTests();
    }
} // namespace test
