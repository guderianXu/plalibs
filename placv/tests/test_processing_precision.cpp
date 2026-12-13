#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "platest_support.h"

namespace
{
    double referenceInterpolate(double a, double b, double fraction)
    {
        if (fraction == 0.0)
        {
            return a;
        }
        if (fraction == 1.0)
        {
            return b;
        }
        if (!std::isfinite(a) || !std::isfinite(b))
        {
            return (1.0 - fraction) * a + fraction * b;
        }
        return std::lerp(a, b, fraction);
    }

    float nextSample(std::uint32_t& state, unsigned mode, std::size_t index)
    {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        if (mode == 4 || index % 17 == 0)
        {
            return std::bit_cast<float>(mode <= 2 ? 0U : state & 0x80000000U);
        }
        if (mode == 3)
        {
            return std::bit_cast<float>(state);
        }
        if (mode == 5)
        {
            const std::array<float, 10> values{std::numeric_limits<float>::max(),
                -std::numeric_limits<float>::max(), std::numeric_limits<float>::denorm_min(),
                -std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::quiet_NaN(),
                std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                1.0F, -1.0F, 0.0F};
            return values[index % values.size()];
        }
        const std::uint32_t exponent = (mode == 0 ? 100U : mode == 1 ? 0U : 229U) + state % 26;
        return std::bit_cast<float>((state & 0x807FFFFFU) | (exponent << 23));
    }

    void compareResize(unsigned mode)
    {
        const std::array<placv::Size, 8> shapes{{{12, 10}, {2, 2}, {2, 6}, {6, 2}, {1, 1}, {18, 14}, {514, 6}, {1026, 6}}};
        for (const placv::Size shape : shapes)
        {
            for (const std::size_t bands : {1U, 2U, 3U, 4U, 5U})
            {
                placv::Image parent(shape.width + 3, shape.height + 2, placv::PixelType::Float32, bands);
                const placv::ImageView source = parent.view({1, 1, shape.width, shape.height});
                std::uint32_t state = 0x12345678U;
                for (std::size_t y = 0; y < shape.height; ++y)
                {
                    const std::span<float> row = source.row<float>(y);
                    for (std::size_t i = 0; i < row.size(); ++i)
                    {
                        row[i] = nextSample(state, mode >= 6 ? 0 : mode, i + row.size() * y);
                    }
                    if (mode >= 6)
                    {
                        const std::array<float, 4> exceptional{std::numeric_limits<float>::quiet_NaN(), -0.0F,
                            std::numeric_limits<float>::max(), std::numeric_limits<float>::denorm_min()};
                        const std::size_t boundary = mode == 6 ? 254 : mode == 7 ? 510 : shape.width / 2;
                        const std::size_t x = std::min(shape.width - 1, boundary + (y % 2) * 2);
                        source.at<float>(x, y, 0) = exceptional[y % exceptional.size()];
                    }
                }
                const std::array<placv::Size, 3> targets{{
                    {std::max(std::size_t{1}, shape.width / 2), std::max(std::size_t{1}, shape.height / 2)},
                    {7, 8}, {19, 17}}};
                for (const placv::Size size : targets)
                {
                    PT_SCOPED_TRACE("mode=" << mode << "; bands=" << bands << "; input="
                        << shape.width << 'x' << shape.height << "; output=" << size.width << 'x' << size.height);
                    placv::Image output(size.width + 4, size.height + 2, placv::PixelType::Float32, bands);
                    std::fill(output.samples<float>().begin(), output.samples<float>().end(), -123456.0F);
                    const placv::ImageView destination = output.view({2, 1, size.width, size.height});
                    placv::resize(source, destination, placv::Interpolation::Linear);
                    const double x_ratio = static_cast<double>(shape.width) / static_cast<double>(size.width);
                    const double y_ratio = static_cast<double>(shape.height) / static_cast<double>(size.height);
                    for (std::size_t y = 0; y < size.height; ++y)
                    {
                        const double sy = std::clamp((static_cast<double>(y) + 0.5) * y_ratio - 0.5,
                                                    0.0, static_cast<double>(shape.height - 1));
                        const std::size_t top = static_cast<std::size_t>(sy);
                        const std::size_t bottom = std::min(top + 1, shape.height - 1);
                        const double fy = sy - static_cast<double>(top);
                        for (std::size_t x = 0; x < size.width; ++x)
                        {
                            const double sx = std::clamp((static_cast<double>(x) + 0.5) * x_ratio - 0.5,
                                                        0.0, static_cast<double>(shape.width - 1));
                            const std::size_t left = static_cast<std::size_t>(sx);
                            const std::size_t right = std::min(left + 1, shape.width - 1);
                            const double fx = sx - static_cast<double>(left);
                            for (std::size_t c = 0; c < bands; ++c)
                            {
                                const float expected = static_cast<float>(referenceInterpolate(
                                    referenceInterpolate(source.at<float>(left, top, c),
                                                         source.at<float>(right, top, c), fx),
                                    referenceInterpolate(source.at<float>(left, bottom, c),
                                                         source.at<float>(right, bottom, c), fx), fy));
                                const float actual = destination.at<float>(x, y, c);
                                PT_SCOPED_TRACE("x=" << x << "; y=" << y << "; band=" << c);
                                if (std::isnan(expected))
                                {
                                    PT_ASSERT_TRUE(std::isnan(actual));
                                }
                                else
                                {
                                    PT_ASSERT_EQ(std::bit_cast<std::uint32_t>(expected),
                                                 std::bit_cast<std::uint32_t>(actual));
                                }
                            }
                        }
                    }
                    for (std::size_t y = 0; y < output.height(); ++y)
                    {
                        for (std::size_t x = 0; x < output.width(); ++x)
                        {
                            if (x < 2 || x >= size.width + 2 || y == 0 || y > size.height)
                            {
                                for (std::size_t c = 0; c < bands; ++c)
                                {
                                    PT_ASSERT_EQ(-123456.0F, output.at<float>(x, y, c));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

PT_TEST(ResizePrecision, bounded_float_rows)
{
    for (const unsigned mode : {0U, 1U, 2U, 4U})
    {
        compareResize(mode);
    }
}

PT_TEST(ResizePrecision, exceptional_float_rows)
{
    for (const unsigned mode : {3U, 5U})
    {
        compareResize(mode);
    }
}

namespace
{
    int referenceBorder(int position, int size, placv::BorderMode border)
    {
        if (size == 1)
        {
            return 0;
        }
        if (border == placv::BorderMode::Replicate)
        {
            return std::clamp(position, 0, size - 1);
        }
        while (position < 0 || position >= size)
        {
            position = position < 0 ? -position : 2 * size - 2 - position;
        }
        return position;
    }

    void compareGaussian()
    {
        const std::array<placv::Size, 5> shapes{{{1, 1}, {2, 3}, {4, 2}, {5, 5}, {13, 17}}};
        for (const placv::Size shape : shapes)
        {
            for (const std::size_t bands : {1U, 3U})
            {
                for (const unsigned mode : {0U, 1U, 2U, 5U, 6U, 7U, 8U})
                {
                    placv::Image parent(shape.width + 3, shape.height + 2, placv::PixelType::Float32, bands);
                    const placv::ImageView source = parent.view({1, 1, shape.width, shape.height});
                    std::uint32_t state = 0x12345678U;
                    for (std::size_t y = 0; y < shape.height; ++y)
                    {
                        const std::span<float> row = source.row<float>(y);
                        for (std::size_t i = 0; i < row.size(); ++i)
                        {
                            row[i] = mode < 6 ? nextSample(state, mode, i + row.size() * y)
                                : mode == 6 ? std::numeric_limits<float>::max()
                                : mode == 7 ? -std::numeric_limits<float>::max() : -0.0F;
                        }
                    }
                    for (const placv::BorderMode border : {placv::BorderMode::Reflect101, placv::BorderMode::Replicate})
                    {
                        for (const double sigma : {1.2, std::numeric_limits<double>::min()})
                        {
                            PT_SCOPED_TRACE("shape=" << shape.width << 'x' << shape.height << "; bands=" << bands
                                << "; mode=" << mode << "; sigma=" << sigma << "; border=" << static_cast<int>(border));
                            std::array<double, 5> kernel{};
                            double sum = 0.0;
                            for (int k = 0; k < 5; ++k)
                            {
                                const double distance = static_cast<double>(k - 2) / sigma;
                                kernel[k] = std::exp(-0.5 * distance * distance);
                                sum += kernel[k];
                            }
                            for (double& weight : kernel)
                            {
                                weight /= sum;
                            }
                            std::vector<double> horizontal(shape.width * shape.height * bands, 0.0);
                            for (std::size_t y = 0; y < shape.height; ++y)
                            {
                                for (std::size_t x = 0; x < shape.width; ++x)
                                {
                                    for (std::size_t c = 0; c < bands; ++c)
                                    {
                                        double value = 0.0;
                                        for (int k = 0; k < 5; ++k)
                                        {
                                            if (kernel[k] != 0.0)
                                            {
                                                const int sx = referenceBorder(static_cast<int>(x) + k - 2,
                                                                               static_cast<int>(shape.width), border);
                                                value += kernel[k] * source.at<float>(static_cast<std::size_t>(sx), y, c);
                                            }
                                        }
                                        horizontal[(y * shape.width + x) * bands + c] = value;
                                    }
                                }
                            }
                            placv::Image output(shape.width + 4, shape.height + 2, placv::PixelType::Float32, bands);
                            std::fill(output.samples<float>().begin(), output.samples<float>().end(), -123456.0F);
                            const placv::ImageView destination = output.view({2, 1, shape.width, shape.height});
                            placv::gaussianBlur(source, destination, 5, sigma, border);
                            for (std::size_t y = 0; y < shape.height; ++y)
                            {
                                for (std::size_t x = 0; x < shape.width; ++x)
                                {
                                    for (std::size_t c = 0; c < bands; ++c)
                                    {
                                        double value = 0.0;
                                        for (int k = 0; k < 5; ++k)
                                        {
                                            if (kernel[k] != 0.0)
                                            {
                                                const int sy = referenceBorder(static_cast<int>(y) + k - 2,
                                                                               static_cast<int>(shape.height), border);
                                                value += kernel[k] * horizontal[(static_cast<std::size_t>(sy) * shape.width + x) * bands + c];
                                            }
                                        }
                                        const float expected = value > std::numeric_limits<float>::max()
                                            ? std::numeric_limits<float>::infinity()
                                            : value < -std::numeric_limits<float>::max()
                                                ? -std::numeric_limits<float>::infinity() : static_cast<float>(value);
                                        const float actual = destination.at<float>(x, y, c);
                                        if (std::isnan(expected))
                                        {
                                            PT_ASSERT_TRUE(std::isnan(actual));
                                        }
                                        else
                                        {
                                            PT_ASSERT_EQ(std::bit_cast<std::uint32_t>(expected), std::bit_cast<std::uint32_t>(actual));
                                        }
                                    }
                                }
                            }
                            for (std::size_t y = 0; y < output.height(); ++y)
                            {
                                for (std::size_t x = 0; x < output.width(); ++x)
                                {
                                    if (x < 2 || x >= shape.width + 2 || y == 0 || y > shape.height)
                                    {
                                        for (std::size_t c = 0; c < bands; ++c)
                                        {
                                            PT_ASSERT_EQ(-123456.0F, output.at<float>(x, y, c));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

PT_TEST(GaussianPrecision, five_tap_float_rows)
{
    compareGaussian();
}

PT_TEST(ResizePrecision, sparse_exception_blocks)
{
    for (const unsigned mode : {6U, 7U, 8U})
    {
        compareResize(mode);
    }
}
