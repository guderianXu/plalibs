#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;

        template <typename T> void checkBorders(const Image& parent, ImageRegion region)
        {
            for (std::size_t y = 0; y < parent.height(); ++y)
            {
                for (std::size_t x = 0; x < parent.width(); ++x)
                {
                    if (x >= region.x && x < region.x + region.width && y >= region.y && y < region.y + region.height)
                    {
                        continue;
                    }
                    for (std::size_t c = 0; c < parent.bands(); ++c)
                    {
                        require(parent.at<T>(x, y, c) == T{99}, "Resampling wrote outside destination ROI");
                    }
                }
            }
        }

        template <typename T> void resampleType()
        {
            Image input({5, 4, 3, pixelTypeOf<T>(), ColorModel::RGB});
            const auto source = input.view().subview({1, 1, 3, 2});
            for (std::size_t y = 0; y < 2; ++y)
            {
                for (std::size_t x = 0; x < 3; ++x)
                {
                    for (std::size_t c = 0; c < 3; ++c)
                    {
                        source.template at<T>(x, y, c) = static_cast<T>(10 + 10 * x + 40 * y + 3 * c);
                    }
                }
            }
            for (const auto interpolation : {Interpolation::Nearest, Interpolation::Linear})
            {
                for (const auto size : {ImageRegion{2, 1, 5, 3}, ImageRegion{2, 1, 2, 1}, ImageRegion{2, 1, 3, 2}})
                {
                    Image output({size.width + 4, size.height + 2, 3, pixelTypeOf<T>(), ColorModel::RGB});
                    std::fill(output.samples<T>().begin(), output.samples<T>().end(), T{99});
                    const auto destination = output.view().subview(size);
                    resize(source, destination, interpolation);
                    for (std::size_t y = 0; y < size.height; ++y)
                    {
                        for (std::size_t x = 0; x < size.width; ++x)
                        {
                            const double sx =
                                interpolation == Interpolation::Nearest
                                    ? static_cast<double>(x * 3 / size.width)
                                    : std::clamp(
                                          (static_cast<double>(x) + .5) * (3.0 / static_cast<double>(size.width)) - .5,
                                          0.0,
                                          2.0);
                            const double sy =
                                interpolation == Interpolation::Nearest
                                    ? static_cast<double>(y * 2 / size.height)
                                    : std::clamp(
                                          (static_cast<double>(y) + .5) * (2.0 / static_cast<double>(size.height)) - .5,
                                          0.0,
                                          1.0);
                            for (std::size_t c = 0; c < 3; ++c)
                            {
                                // A linear ramp has an analytic bilinear interpolation value.
                                double expected = 10 + 10 * sx + 40 * sy + 3 * static_cast<double>(c);
                                if constexpr (std::is_integral_v<T>)
                                {
                                    expected = std::round(expected);
                                }
                                require(std::abs(destination.template at<T>(x, y, c) - expected) < 1e-5,
                                        "Destination resize differs from analytic ramp reference");
                            }
                        }
                    }
                    checkBorders<T>(output, size);
                }
            }
            for (const auto axis : {FlipAxis::Horizontal, FlipAxis::Vertical, FlipAxis::Both})
            {
                Image output({7, 5, 3, pixelTypeOf<T>(), ColorModel::RGB});
                std::fill(output.samples<T>().begin(), output.samples<T>().end(), T{99});
                const ImageRegion region{2, 2, 3, 2};
                const auto destination = output.view().subview(region);
                flip(source, destination, axis);
                for (std::size_t y = 0; y < 2; ++y)
                {
                    for (std::size_t x = 0; x < 3; ++x)
                    {
                        const auto sx = axis == FlipAxis::Vertical ? x : 2 - x;
                        const auto sy = axis == FlipAxis::Horizontal ? y : 1 - y;
                        for (std::size_t c = 0; c < 3; ++c)
                        {
                            require(destination.template at<T>(x, y, c) == source.template at<T>(sx, sy, c),
                                    "Destination flip changed the pixel or band order");
                        }
                    }
                }
                checkBorders<T>(output, region);
            }
        }

        void specialValues()
        {
            Image source({3, 2, 1, PixelType::Float64});
            const double nan = std::bit_cast<double>(std::uint64_t{0x7ff8000000001234});
            const double inf = std::numeric_limits<double>::infinity();
            const double values[] = {-0.0, nan, inf, -inf, 3.0, 7.0};
            std::copy(std::begin(values), std::end(values), source.samples<double>().begin());
            Image output(source.info());
            for (const auto interpolation : {Interpolation::Nearest, Interpolation::Linear})
            {
                resize(source.view(), output.view(), interpolation);
                require(std::equal(source.bytes().begin(), source.bytes().end(), output.bytes().begin()),
                        "Identity resize must preserve NaN payloads, signed zeros and infinities");
            }
            Image nearest({6, 4, 1, PixelType::Float64});
            resize(source.view(), nearest.view(), Interpolation::Nearest);
            for (std::size_t y = 0; y < 4; ++y)
            {
                for (std::size_t x = 0; x < 6; ++x)
                {
                    require(std::bit_cast<std::uint64_t>(nearest.at<double>(x, y)) ==
                                std::bit_cast<std::uint64_t>(source.at<double>(x / 2, y / 2)),
                            "Nearest resize changed floating-point bit patterns");
                }
            }
            Image linear({5, 3, 1, PixelType::Float64});
            resize(source.view(), linear.view(), Interpolation::Linear);
            require(std::signbit(linear.at<double>(0, 0)) && std::isnan(linear.at<double>(1, 0)) &&
                        linear.at<double>(4, 0) == inf && linear.at<double>(4, 2) == 7,
                    "Linear resize changed contributing or zero-weight NaN/Inf behavior");
            for (const auto axis : {FlipAxis::Horizontal, FlipAxis::Vertical, FlipAxis::Both})
            {
                flip(source.view(), output.view(), axis);
                for (std::size_t y = 0; y < 2; ++y)
                {
                    for (std::size_t x = 0; x < 3; ++x)
                    {
                        const auto sx = axis == FlipAxis::Vertical ? x : 2 - x;
                        const auto sy = axis == FlipAxis::Horizontal ? y : 1 - y;
                        require(std::bit_cast<std::uint64_t>(output.at<double>(x, y)) ==
                                    std::bit_cast<std::uint64_t>(source.at<double>(sx, sy)),
                                "Flip changed floating-point bit patterns");
                    }
                }
            }
        }

        void invalidDestinations()
        {
            Image source({5, 4, 3, PixelType::UInt16, ColorModel::RGB});
            Image output(source.info());
            std::fill(
                source.samples<std::uint16_t>().begin(), source.samples<std::uint16_t>().end(), std::uint16_t{42});
            std::fill(
                output.samples<std::uint16_t>().begin(), output.samples<std::uint16_t>().end(), std::uint16_t{99});
            throws<placv::ArgumentError>([&] { resize(source.view(), source.view()); });
            throws<placv::ArgumentError>([&] { flip(source.view(), source.view(), FlipAxis::Both); });
            auto part = source.view().subview({0, 0, 4, 4});
            auto overlap = source.view().subview({1, 0, 4, 4});
            throws<placv::ArgumentError>([&] { resize(part, overlap, Interpolation::Nearest); });
            throws<placv::ArgumentError>([&] { flip(part, overlap, FlipAxis::Horizontal); });
            throws<placv::ArgumentError>([&] { resize(source.view(), output.view(), static_cast<Interpolation>(99)); });
            throws<placv::ArgumentError>([&] { flip(source.view(), output.view(), static_cast<FlipAxis>(99)); });
            throws<placv::ArgumentError>(
                [&] { flip(source.view(), output.view().subview({0, 0, 4, 4}), FlipAxis::Vertical); });
            for (const auto info : {ImageInfo{5, 4, 3, PixelType::UInt8, ColorModel::RGB},
                                    ImageInfo{5, 4, 1, PixelType::UInt16, ColorModel::Gray}})
            {
                Image wrong(info);
                throws<placv::ArgumentError>([&] { resize(source.view(), wrong.view()); });
                throws<placv::ArgumentError>([&] { flip(source.view(), wrong.view(), FlipAxis::Horizontal); });
            }
            Image unlabelled({5, 4, 3, PixelType::UInt16, ColorModel::Unspecified});
            resize(source.view(), unlabelled.view());
            flip(source.view(), unlabelled.view(), FlipAxis::Horizontal);
            require(unlabelled.at<std::uint16_t>(0, 0) == 42 && unlabelled.info().colorModel == ColorModel::Unspecified,
                    "Resampling must accept and retain the target view's color label");
            Image empty;
            throws<placv::ArgumentError>([&] { resize(source.view(), empty.view()); });
            throws<placv::ArgumentError>([&] { flip(source.view(), empty.view(), FlipAxis::Vertical); });
            require(std::all_of(source.samples<std::uint16_t>().begin(),
                                source.samples<std::uint16_t>().end(),
                                [](auto v) { return v == 42; }) &&
                        std::all_of(output.samples<std::uint16_t>().begin(),
                                    output.samples<std::uint16_t>().end(),
                                    [](auto v) { return v == 99; }),
                    "Invalid resampling call changed source or destination");

            Image shared({8, 3, 1, PixelType::UInt16});
            auto left = shared.view().subview({0, 0, 3, 2});
            auto right = shared.view().subview({5, 1, 3, 2});
            left.at<std::uint16_t>(0, 0) = 23;
            left.at<std::uint16_t>(2, 1) = 67;
            resize(left, right);
            require(right.at<std::uint16_t>(0, 0) == 23 && right.at<std::uint16_t>(2, 1) == 67,
                    "Disjoint ROIs sharing an owner should allow resize");
            flip(left, right, FlipAxis::Both);
            require(right.at<std::uint16_t>(2, 1) == 23 && right.at<std::uint16_t>(0, 0) == 67,
                    "Disjoint ROIs sharing an owner should allow flip");
        }
    } // namespace

    void resampleDestinationTests()
    {
        resampleType<std::uint8_t>();
        resampleType<std::int8_t>();
        resampleType<std::uint16_t>();
        resampleType<std::int16_t>();
        resampleType<std::uint32_t>();
        resampleType<std::int32_t>();
        resampleType<float>();
        resampleType<double>();
        specialValues();
        invalidDestinations();
    }
} // namespace test
