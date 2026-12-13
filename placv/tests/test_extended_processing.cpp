#include <algorithm>
#include <cmath>
#include <limits>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;

        template <typename T> void neighborhoodReference()
        {
            Image parent(6, 5, pixelTypeOf<T>(), 2);
            const ImageView source = parent.view({1, 1, 3, 3});
            for (std::size_t y = 0; y < 3; ++y)
            {
                for (std::size_t x = 0; x < 3; ++x)
                {
                    source.at<T>(x, y, 0) = static_cast<T>(x + 5 * y);
                    source.at<T>(x, y, 1) = static_cast<T>(40 - 2 * x - 3 * y);
                }
            }
            const Image average = meanBlur(source, 3, BorderMode::Replicate);
            const Image median = medianBlur(source, 3);
            const Image minimum = erode(source, 3, MorphShape::Rectangle, 1, BorderMode::Replicate);
            const Image maximum = dilate(source, 3, MorphShape::Rectangle, 1, BorderMode::Replicate);
            for (int y = 0; y < 3; ++y)
            {
                for (int x = 0; x < 3; ++x)
                {
                    for (std::size_t c = 0; c < 2; ++c)
                    {
                        std::vector<double> window;
                        double sum = 0;
                        for (int dy = -1; dy <= 1; ++dy)
                        {
                            for (int dx = -1; dx <= 1; ++dx)
                            {
                                const double value = source.at<T>(static_cast<std::size_t>(std::clamp(x + dx, 0, 2)),
                                                                  static_cast<std::size_t>(std::clamp(y + dy, 0, 2)),
                                                                  c);
                                sum += value;
                                window.push_back(value);
                            }
                        }
                        std::sort(window.begin(), window.end());
                        const double expected = std::is_integral_v<T> ? std::round(sum / 9) : sum / 9;
                        require(std::abs(static_cast<double>(average.at<T>(x, y, c)) - expected) < 2e-6,
                                "Mean filter differs from direct 2D reference");
                        require(median.at<T>(x, y, c) == window[4] && minimum.at<T>(x, y, c) == window.front() &&
                                    maximum.at<T>(x, y, c) == window.back(),
                                "Median/morphology differs from sorted window reference");
                    }
                }
            }
            Image output;
            medianBlur(source, output);
            const std::byte* address = output.bytes().data();
            medianBlur(source, output);
            require(output.bytes().data() == address, "Median owner output did not reuse storage");
            const Image zero = morphology(source, MorphOperation::Gradient, 1);
            for (const T value : zero.samples<T>())
            {
                require(value == T{}, "Unit-kernel morphology gradient should be zero");
            }
            const Image identity = erode(source, 3, MorphShape::Cross, 0);
            require(identity.at<T>(2, 1, 1) == source.at<T>(2, 1, 1), "Zero iterations must preserve pixels");
        }

        void histogramTests()
        {
            for (const PixelType type : {PixelType::UInt8, PixelType::UInt16})
            {
                Image values(4, 1, type);
                if (type == PixelType::UInt8)
                {
                    const std::array<std::uint8_t, 4> samples{10, 10, 200, 200};
                    std::copy(samples.begin(), samples.end(), values.samples<std::uint8_t>().begin());
                }
                else
                {
                    const std::array<std::uint16_t, 4> samples{10, 10, 60000, 60000};
                    std::copy(samples.begin(), samples.end(), values.samples<std::uint16_t>().begin());
                }
                require(otsuThreshold(values) == 10, "Otsu must choose the first best separating threshold");
                const Image binary = thresholdOtsu(values);
                require(countNonZero(binary) == 2, "Otsu binary result has incorrect classification");
                const Image inverse = thresholdOtsu(values, 1, ThresholdMode::BinaryInverse);
                require(countNonZero(inverse) == 2, "Otsu inverse result has incorrect classification");
                const Image equalized = equalizeHist(values);
                const Image local = clahe(values, 0, 1, 1);
                if (type == PixelType::UInt8)
                {
                    require(equalized.at<std::uint8_t>(0, 0) == 0 && equalized.at<std::uint8_t>(3, 0) == 255 &&
                                local.at<std::uint8_t>(0, 0) == 128 && local.at<std::uint8_t>(3, 0) == 255,
                            "8-bit histogram CDF mapping is incorrect");
                }
                else
                {
                    require(equalized.at<std::uint16_t>(0, 0) == 0 && equalized.at<std::uint16_t>(3, 0) == 65535 &&
                                local.at<std::uint16_t>(0, 0) == 32768 && local.at<std::uint16_t>(3, 0) == 65535,
                            "16-bit histogram methods must retain all 65536 bins");
                }
                Image constant(3, 2, type);
                if (type == PixelType::UInt8)
                {
                    std::fill(constant.samples<std::uint8_t>().begin(),
                              constant.samples<std::uint8_t>().end(),
                              std::uint8_t{31});
                }
                else
                {
                    std::fill(constant.samples<std::uint16_t>().begin(),
                              constant.samples<std::uint16_t>().end(),
                              std::uint16_t{31000});
                }
                const Image flat = equalizeHist(constant);
                require(std::equal(flat.bytes().begin(), flat.bytes().end(), constant.bytes().begin()),
                        "Equalization should preserve constant images");
                for (const AdaptiveMethod method : {AdaptiveMethod::Mean, AdaptiveMethod::Gaussian})
                {
                    const Image positive = adaptiveThreshold(constant, 3, 1, method);
                    const Image negative = adaptiveThreshold(constant, 3, -1, method);
                    require(countNonZero(positive) == 6 && countNonZero(negative) == 0,
                            "Adaptive threshold constant/offset behavior is incorrect");
                }
            }
        }

        void claheBoundaryTests()
        {
            Image flat8(2, 2);
            std::fill(flat8.samples<std::uint8_t>().begin(), flat8.samples<std::uint8_t>().end(), std::uint8_t{100});
            Image flat16(2, 2, PixelType::UInt16);
            std::fill(
                flat16.samples<std::uint16_t>().begin(), flat16.samples<std::uint16_t>().end(), std::uint16_t{100});
            const Image clipped8 = clahe(flat8, 1, 1, 1);
            const Image clipped16 = clahe(flat16, 1, 1, 1);
            require(clipped8.at<std::uint8_t>(0, 0) == 191 && clipped16.at<std::uint16_t>(0, 0) == 32768,
                    "CLAHE clipping/residual redistribution differs from hand-computed CDF");
            Image source(5, 3);
            const std::array<std::uint8_t, 5> samples{0, 0, 100, 100, 200};
            for (std::size_t y = 0; y < 3; ++y)
            {
                std::copy(samples.begin(), samples.end(), source.row<std::uint8_t>(y).begin());
            }
            // Reflect101 padding produces right tiles [100,200,100], not [100,200,200].
            // Left CDF(100)=255, right CDF(100)=170; center interpolation gives 241 and 213.
            const std::array<std::uint8_t, 5> expected{170, 170, 241, 213, 255};
            Image parent(7, 5);
            std::fill(parent.samples<std::uint8_t>().begin(), parent.samples<std::uint8_t>().end(), std::uint8_t{17});
            clahe(source, parent.view({1, 1, 5, 3}), 0, 2, 2);
            for (std::size_t y = 0; y < 5; ++y)
            {
                for (std::size_t x = 0; x < 7; ++x)
                {
                    const std::uint8_t value = x >= 1 && x <= 5 && y >= 1 && y <= 3 ? expected[x - 1] : 17;
                    require(parent.at<std::uint8_t>(x, y) == value,
                            "CLAHE padding/interpolation/ROI sentinel mismatch");
                }
            }
            const Image saved = parent.clone();
            throws<placv::ArgumentError>([&]() -> void { clahe(source, parent, 2, 0, 2); });
            require(parent.info() == saved.info() &&
                        std::equal(parent.bytes().begin(), parent.bytes().end(), saved.bytes().begin()),
                    "Invalid CLAHE grid changed the destination");
        }

        void morphologyAndBits()
        {
            Image impulse(5, 5);
            impulse.at<std::uint8_t>(2, 2) = 255;
            const Image cross = dilate(impulse, 3, MorphShape::Cross);
            const Image ellipse = dilate(impulse, 3, MorphShape::Ellipse);
            const Image square = dilate(impulse);
            require(countNonZero(cross) == 5 && countNonZero(ellipse) == 5 && countNonZero(square) == 9,
                    "Morphology footprint is incorrect");
            const Image opened = morphology(impulse, MorphOperation::Open);
            const Image top_hat = morphology(impulse, MorphOperation::TopHat);
            const Image closed = morphology(impulse, MorphOperation::Close);
            const Image black_hat = morphology(impulse, MorphOperation::BlackHat);
            require(countNonZero(opened) == 0 && countNonZero(top_hat) == 1 && countNonZero(closed) == 1 &&
                        countNonZero(black_hat) == 0,
                    "Opening/closing/top-hat/black-hat composition is incorrect");
            Image left(2, 1, PixelType::Int16);
            Image right(2, 1, PixelType::Int16);
            left.at<std::int16_t>(0, 0) = -1;
            left.at<std::int16_t>(1, 0) = 0x55;
            right.at<std::int16_t>(0, 0) = 0x1234;
            right.at<std::int16_t>(1, 0) = 0x0f;
            const Image both = bitwiseAnd(left, right);
            const Image either = bitwiseOr(left, right);
            const Image different = bitwiseXor(left, right);
            const Image inverted = bitwiseNot(left);
            require(both.at<std::int16_t>(0, 0) == 0x1234 && either.at<std::int16_t>(1, 0) == 0x5f &&
                        different.at<std::int16_t>(1, 0) == 0x5a && inverted.at<std::int16_t>(0, 0) == 0,
                    "Integral bitwise semantics are incorrect");
            Image floating(3, 3, PixelType::Float64);
            floating.at<double>(0, 0) = std::numeric_limits<double>::quiet_NaN();
            const Image median = medianBlur(floating);
            const Image minimum = erode(floating);
            require(std::isnan(median.at<double>(0, 0)) && std::isnan(minimum.at<double>(0, 0)),
                    "Neighbourhood methods must propagate selected NaN");
            throws<placv::ArgumentError>([&] { static_cast<void>(bitwiseNot(floating)); });
            throws<placv::ArgumentError>([&] { static_cast<void>(equalizeHist(floating)); });
            throws<placv::ArgumentError>([&] { meanBlur(impulse, impulse); });
            throws<placv::ArgumentError>([&] { static_cast<void>(medianBlur(impulse, 2)); });
            throws<placv::ArgumentError>([&] { static_cast<void>(clahe(impulse, -1)); });
        }
    } // namespace

    void extendedProcessingTests()
    {
        neighborhoodReference<std::uint8_t>();
        neighborhoodReference<std::int8_t>();
        neighborhoodReference<std::uint16_t>();
        neighborhoodReference<std::int16_t>();
        neighborhoodReference<std::uint32_t>();
        neighborhoodReference<std::int32_t>();
        neighborhoodReference<float>();
        neighborhoodReference<double>();
        histogramTests();
        claheBoundaryTests();
        morphologyAndBits();
    }
} // namespace test
