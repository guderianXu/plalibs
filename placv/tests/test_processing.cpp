#include <algorithm>
#include <cmath>
#include <limits>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;

        template <typename T> void typedOperations()
        {
            Image image({5, 4, 3, pixelTypeOf<T>(), ColorModel::RGB});
            for (std::size_t y = 0; y < image.height(); ++y)
            {
                for (std::size_t x = 0; x < image.width(); ++x)
                {
                    for (std::size_t c = 0; c < 3; ++c)
                    {
                        image.at<T>(x, y, c) = static_cast<T>(y * 20 + x * 3 + c);
                    }
                }
            }
            const ConstImageView roi = image.view().subview({1, 1, 3, 2});
            require(!roi.isContinuous(), "Processing fixture must have a stride");
            auto channels = split(roi);
            const std::array<ConstImageView, 3> views{channels[0].view(), channels[1].view(), channels[2].view()};
            auto joined = merge(views, ColorModel::RGB);
            auto converted = convertTo(roi, PixelType::Float64, 2, 1);
            auto reversed = flip(roi, FlipAxis::Both);
            Image nearest = resize(roi, {6, 4}, Interpolation::Nearest);
            Image linear_identity = resize(roi, {3, 2});
            auto difference = absdiff(roi, joined.view());
            Image weighted = addWeighted(roi, joined.view(), {.alpha = .25, .beta = .75});
            auto gray = cvtColor(roi, ColorConversion::RGBToGray);
            auto binary = threshold(roi, 30, 100);
            auto normalized = normalizeMinMax(roi, 0, 1, PixelType::Float64);
            const auto stats = statistics(roi);
            for (std::size_t y = 0; y < 2; ++y)
            {
                for (std::size_t x = 0; x < 3; ++x)
                {
                    for (std::size_t c = 0; c < 3; ++c)
                    {
                        const auto expected = static_cast<T>((y + 1) * 20 + (x + 1) * 3 + c);
                        require(joined.template at<T>(x, y, c) == expected, "split/merge ROI failed");
                        require(converted.at<double>(x, y, c) == 2.0 * expected + 1, "Conversion ROI failed");
                        require(reversed.template at<T>(2 - x, 1 - y, c) == expected, "Flip ROI failed");
                        require(nearest.template at<T>(2 * x + 1, 2 * y + 1, c) == expected, "Nearest ROI failed");
                        require(linear_identity.template at<T>(x, y, c) == expected, "Linear identity failed");
                        require(difference.template at<T>(x, y, c) == 0, "absdiff failed");
                        require(weighted.template at<T>(x, y, c) == expected, "addWeighted failed");
                        require(binary.template at<T>(x, y, c) == static_cast<T>(expected > 30 ? 100 : 0),
                                "Threshold failed");
                        require(std::abs(normalized.at<double>(x, y, c) - (20.0 * y + 3.0 * x) / 26.0) < 1e-12,
                                "Per-band normalization failed");
                    }
                    const double expected_gray = (y + 1) * 20.0 + (x + 1) * 3.0 + .815;
                    const double expected = std::is_integral_v<T> ? std::round(expected_gray) : expected_gray;
                    require(std::abs(static_cast<double>(gray.template at<T>(x, y)) - expected) < 1e-5,
                            "RGB grayscale conversion failed");
                }
            }
            require(stats[0].count == 6 && stats[0].minimum == 23 && stats[0].maximum == 49 && stats[0].mean == 36,
                    "Statistics values failed");
            require(std::abs(stats[0].standardDeviation - std::sqrt(106.0)) < 1e-12, "Population stddev failed");
            require(stats[0].maximumPosition.x == 2 && stats[0].maximumPosition.y == 1,
                    "Statistics ROI coordinates failed");
            require(converted.metadata().bands.empty() && converted.metadata().format.empty(),
                    "Output metadata should be empty");
        }

        void conversionEdges()
        {
            Image source({9, 1, 1, PixelType::Float64});
            const double inf = std::numeric_limits<double>::infinity();
            const double nan = std::numeric_limits<double>::quiet_NaN();
            const double values[] = {-inf, -32768.9, -.5, .5, 65535.9, 4294967295.0, inf, nan, 1e100};
            std::copy(std::begin(values), std::end(values), source.samples<double>().begin());
            auto u8 = convertTo(source.view(), PixelType::UInt8);
            auto i8 = convertTo(source.view(), PixelType::Int8);
            auto u16 = convertTo(source.view(), PixelType::UInt16);
            auto i16 = convertTo(source.view(), PixelType::Int16);
            auto u32 = convertTo(source.view(), PixelType::UInt32);
            auto i32 = convertTo(source.view(), PixelType::Int32);
            auto f32 = convertTo(source.view(), PixelType::Float32);
            require(u8.at<std::uint8_t>(4, 0) == 255 && i8.at<std::int8_t>(2, 0) == -1, "8-bit saturation/rounding");
            require(u16.at<std::uint16_t>(4, 0) == 65535 && i16.at<std::int16_t>(1, 0) == -32768, "16-bit saturation");
            require(u32.at<std::uint32_t>(5, 0) == UINT32_MAX && i32.at<std::int32_t>(5, 0) == INT32_MAX,
                    "32-bit saturation");
            require(i32.at<std::int32_t>(0, 0) == INT32_MIN && i32.at<std::int32_t>(7, 0) == 0,
                    "Nonfinite integer conversion");
            require(std::isnan(f32.at<float>(7, 0)) && std::isinf(f32.at<float>(8, 0)),
                    "Floating conversion must preserve nonfinite");
            require(u8.at<std::uint8_t>(2, 0) == 0 && u8.at<std::uint8_t>(3, 0) == 1, "Half-away rounding");
            Image large({2, 1, 1, PixelType::UInt32});
            large.at<std::uint32_t>(0, 0) = UINT32_MAX;
            large.at<std::uint32_t>(1, 0) = 16777217;
            auto identity = convertTo(large.view(), PixelType::UInt32);
            require(identity.at<std::uint32_t>(0, 0) == UINT32_MAX && identity.at<std::uint32_t>(1, 0) == 16777217,
                    "UInt32 conversion lost integer precision");
            Image saturated = addWeighted(large.view(), large.view(), {.alpha = 2, .beta = 1});
            require(saturated.at<std::uint32_t>(0, 0) == UINT32_MAX, "Arithmetic saturation failed");
        }

        void selectionAndColor()
        {
            Image image({4, 1, 1, PixelType::Float32, ColorModel::Gray});
            const float values[] = {-2, 1, 4, std::numeric_limits<float>::quiet_NaN()};
            std::copy(std::begin(values), std::end(values), image.samples<float>().begin());
            const std::array<double, 1> lower{-2}, upper{1};
            auto mask = inRange(image.view(), lower, upper);
            require(countNonZero(mask.view()) == 2 && countNonZero(image.view()) == 4,
                    "inRange inclusive bounds or NaN semantics");
            const std::array<ThresholdMode, 5> modes{ThresholdMode::Binary,
                                                     ThresholdMode::BinaryInverse,
                                                     ThresholdMode::Truncate,
                                                     ThresholdMode::ToZero,
                                                     ThresholdMode::ToZeroInverse};
            const float expected[5][3] = {{0, 0, 10}, {10, 10, 0}, {-2, 1, 1}, {0, 0, 4}, {-2, 1, 0}};
            for (std::size_t m = 0; m < modes.size(); ++m)
            {
                auto result = threshold(image.view(), 1, 10, modes[m]);
                for (std::size_t i = 0; i < 3; ++i)
                {
                    require(result.at<float>(i, 0) == expected[m][i], "Threshold mode/equality failed");
                }
                require(std::isnan(result.at<float>(3, 0)), "Threshold must retain NaN");
            }
            auto rgb = cvtColor(image.view(), ColorConversion::GrayToRGB);
            require(rgb.bands() == 3 && rgb.at<float>(2, 0, 2) == 4, "Gray to RGB failed");
            Image rgba({1, 1, 4, PixelType::UInt16, ColorModel::RGBA});
            rgba.at<std::uint16_t>(0, 0) = 60000;
            auto gray = cvtColor(rgba.view(), ColorConversion::RGBAToGray);
            auto dropped = cvtColor(rgba.view(), ColorConversion::RGBAToRGB);
            require(gray.at<std::uint16_t>(0, 0) == 17940 && dropped.at<std::uint16_t>(0, 0) == 60000,
                    "RGBA conversion or alpha handling failed");
            Image xy({1, 1, 1, PixelType::Float64});
            xy.at<double>(0, 0) = 3;
            auto y = xy.clone();
            y.at<double>(0, 0) = 4;
            require(magnitude(xy.view(), y.view()).at<double>(0, 0) == 5, "Magnitude failed");
        }

        template <typename T> void floatingThresholdBits()
        {
            Image source({4, 1, 1, pixelTypeOf<T>()});
            source.at<T>(0, 0) = T{-1};
            source.at<T>(1, 0) = T{1};
            source.at<T>(2, 0) = std::numeric_limits<T>::infinity();
            source.at<T>(3, 0) = std::numeric_limits<T>::quiet_NaN();
            for (const auto mode : {ThresholdMode::Binary, ThresholdMode::BinaryInverse})
            {
                const bool inverse = mode == ThresholdMode::BinaryInverse;
                const auto positive_index = inverse ? 0u : 1u;
                const auto zero_index = inverse ? 1u : 0u;
                auto zero = threshold(source.view(), 0, -0.0, mode);
                require(std::signbit(zero.template at<T>(positive_index, 0)) &&
                            !std::signbit(zero.template at<T>(zero_index, 0)),
                        "Threshold signed zero changed");
                auto huge = threshold(source.view(), 0, std::numeric_limits<double>::max(), mode);
                require(huge.template at<T>(zero_index, 0) == T{} && std::isnan(huge.template at<T>(3, 0)),
                        "Threshold zero/NaN selection changed");
                if constexpr (std::is_same_v<T, float>)
                {
                    require(std::isinf(huge.template at<T>(positive_index, 0)), "Threshold Float32 overflow changed");
                }
                else
                {
                    require(huge.template at<T>(positive_index, 0) == std::numeric_limits<double>::max(),
                            "Threshold Float64 precision changed");
                }
            }
        }

        void invalidInputs()
        {
            Image empty;
            Image one({1, 1, 1});
            Image rgb({1, 1, 3, PixelType::UInt8, ColorModel::RGB});
            throws<placv::ArgumentError>([&] { convertTo(empty.view(), PixelType::Float32); });
            throws<placv::ArgumentError>([&] { threshold(empty.view(), 0); });
            throws<placv::ArgumentError>([&] { split(empty.view()); });
            throws<placv::ArgumentError>([&] { merge({}); });
            throws<placv::ArgumentError>([&] { countNonZero(rgb.view()); });
            throws<placv::ArgumentError>([&] { absdiff(one.view(), rgb.view()); });
            throws<placv::ArgumentError>([&] { magnitude(one.view(), one.view()); });
            throws<placv::ArgumentError>([&] { cvtColor(one.view(), ColorConversion::RGBToGray); });
            throws<placv::ArgumentError>([&] { convertTo(one.view(), static_cast<PixelType>(999)); });
            throws<placv::ArgumentError>([&] { threshold(one.view(), 0, 255, static_cast<ThresholdMode>(999)); });
            throws<placv::ArgumentError>(
                [&]
                {
                    addWeighted(one.view(), one.view(), {.alpha = std::numeric_limits<double>::infinity(), .beta = 1});
                });
            const std::array<double, 1> low{2}, high{1};
            throws<placv::ArgumentError>([&] { inRange(one.view(), low, high); });
            throws<placv::ArgumentError>([&] { inRange(rgb.view(), low, high); });
            const std::array<ConstImageView, 2> bands{one.view(), rgb.view()};
            throws<placv::ArgumentError>([&] { merge(bands); });
        }
    } // namespace

    void processingTests()
    {
        typedOperations<std::uint8_t>();
        typedOperations<std::int8_t>();
        typedOperations<std::uint16_t>();
        typedOperations<std::int16_t>();
        typedOperations<std::uint32_t>();
        typedOperations<std::int32_t>();
        typedOperations<float>();
        typedOperations<double>();
        conversionEdges();
        selectionAndColor();
        floatingThresholdBits<float>();
        floatingThresholdBits<double>();
        invalidInputs();
    }
} // namespace test
