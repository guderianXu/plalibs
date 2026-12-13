#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

#include "platest_support.h"

namespace
{
    int meanBorder(int position, int size, placv::BorderMode border)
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

    template <typename T> T meanCast(double value)
    {
        if constexpr (std::is_integral_v<T>)
        {
            value = std::clamp(std::round(value), static_cast<double>(std::numeric_limits<T>::lowest()),
                               static_cast<double>(std::numeric_limits<T>::max()));
        }
        else if constexpr (std::is_same_v<T, float>)
        {
            if (value > std::numeric_limits<float>::max())
            {
                return std::numeric_limits<float>::infinity();
            }
            if (value < -std::numeric_limits<float>::max())
            {
                return -std::numeric_limits<float>::infinity();
            }
        }
        return static_cast<T>(value);
    }

    template <typename T> void compareMean(placv::PixelType type, unsigned mode)
    {
        const std::array<placv::Size, 5> shapes{{{1, 1}, {1, 67}, {2, 3}, {9, 7}, {37, 35}}};
        for (const placv::Size shape : shapes)
        {
            for (const std::size_t bands : {1U, 3U})
            {
                placv::Image input(shape.width + 3, shape.height + 2, type, bands);
                const placv::ImageView source = input.view({1, 1, shape.width, shape.height});
                std::uint32_t state = 0x12345678U;
                for (std::size_t y = 0; y < shape.height; ++y)
                {
                    const std::span<T> row = source.row<T>(y);
                    for (std::size_t i = 0; i < row.size(); ++i)
                    {
                        state ^= state << 13;
                        state ^= state >> 17;
                        state ^= state << 5;
                        if constexpr (std::is_integral_v<T>)
                        {
                            row[i] = mode == 1 ? std::numeric_limits<T>::max()
                                : mode == 2 ? std::numeric_limits<T>::lowest()
                                : mode == 3 ? static_cast<T>((i + y) % 2)
                                : mode == 4 ? ((i + y) % 2 == 0 ? std::numeric_limits<T>::max()
                                                          : std::numeric_limits<T>::lowest())
                                : mode == 5 ? static_cast<T>(std::numeric_limits<T>::max() - (i + y) % 2)
                                : mode == 6 ? static_cast<T>(static_cast<double>(std::numeric_limits<T>::lowest())
                                                            + static_cast<double>((i + y) % 2))
                                : std::bit_cast<T>(static_cast<std::make_unsigned_t<T>>(state));
                        }
                        else
                        {
                            using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
                            const Bits raw = static_cast<Bits>(state) << (sizeof(T) == 4 ? 0 : 32);
                            const std::array<T, 8> special{
                                std::numeric_limits<T>::quiet_NaN(), std::numeric_limits<T>::infinity(),
                                -std::numeric_limits<T>::infinity(), std::numeric_limits<T>::denorm_min(),
                                -std::numeric_limits<T>::max(), std::numeric_limits<T>::max(), T{0}, -T{0}};
                            row[i] = mode == 1 ? static_cast<T>(static_cast<int>(state % 2000001) - 1000000) * T{0.001}
                                : mode == 2 ? -T{0}
                                : mode == 3 ? special[(i + y) % special.size()]
                                : mode == 4 ? std::numeric_limits<T>::max()
                                : mode == 5 ? std::bit_cast<T>(raw)
                                : mode == 6 ? std::numeric_limits<T>::denorm_min() * static_cast<T>(state % 1024)
                                : mode == 7 ? ((i + y) % 2 == 0 ? T{1} : -T{1})
                                : mode == 8 ? static_cast<T>(static_cast<int>((i + y) % 3) - 1)
                                : mode == 9 ? (y < shape.height / 2 ? T{1} : T{0})
                                : static_cast<T>(state % 1000001) * T{0.001};
                        }
                    }
                }
                for (const std::size_t kernel_size : {3U, 7U, 15U, 25U, 27U, 31U, 33U})
                {
                    // Volatile keeps the reference division at runtime under directed rounding.
                    const volatile double denominator = static_cast<double>(kernel_size);
                    const double weight = 1.0 / denominator;
                    const int radius = static_cast<int>(kernel_size / 2);
                    for (const placv::BorderMode border : {placv::BorderMode::Reflect101, placv::BorderMode::Replicate})
                    {
                        PT_SCOPED_TRACE("type=" << static_cast<int>(type) << "; mode=" << mode << "; kernel=" << kernel_size
                            << "; shape=" << shape.width << 'x' << shape.height << "; bands=" << bands
                            << "; border=" << static_cast<int>(border));
                        std::vector<double> horizontal(shape.width * shape.height * bands, 0.0);
                        for (std::size_t y = 0; y < shape.height; ++y)
                        {
                            for (std::size_t x = 0; x < shape.width; ++x)
                            {
                                for (std::size_t c = 0; c < bands; ++c)
                                {
                                    double value = 0.0;
                                    for (std::size_t k = 0; k < kernel_size; ++k)
                                    {
                                        const int sx = meanBorder(static_cast<int>(x + k) - radius,
                                                                  static_cast<int>(shape.width), border);
                                        value += weight * static_cast<double>(source.at<T>(static_cast<std::size_t>(sx), y, c));
                                    }
                                    horizontal[(y * shape.width + x) * bands + c] = value;
                                }
                            }
                        }
                        placv::Image output(shape.width + 4, shape.height + 2, type, bands);
                        std::fill(output.samples<T>().begin(), output.samples<T>().end(), T{42});
                        const placv::ImageView destination = output.view({2, 1, shape.width, shape.height});
                        placv::meanBlur(source, destination, kernel_size, border);
                        for (std::size_t y = 0; y < shape.height; ++y)
                        {
                            for (std::size_t x = 0; x < shape.width; ++x)
                            {
                                for (std::size_t c = 0; c < bands; ++c)
                                {
                                    double value = 0.0;
                                    for (std::size_t k = 0; k < kernel_size; ++k)
                                    {
                                        const int sy = meanBorder(static_cast<int>(y + k) - radius,
                                                                  static_cast<int>(shape.height), border);
                                        value += weight *
                                            horizontal[(static_cast<std::size_t>(sy) * shape.width + x) * bands + c];
                                    }
                                    const T expected = meanCast<T>(value);
                                    const T actual = destination.at<T>(x, y, c);
                                    if constexpr (std::is_floating_point_v<T>)
                                    {
                                        if (std::isnan(expected))
                                        {
                                            PT_ASSERT_TRUE(std::isnan(actual));
                                        }
                                        else
                                        {
                                            using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
                                            PT_ASSERT_EQ(std::bit_cast<Bits>(expected), std::bit_cast<Bits>(actual));
                                        }
                                    }
                                    else
                                    {
                                        PT_ASSERT_EQ(expected, actual);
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
                                        PT_ASSERT_EQ(T{42}, output.at<T>(x, y, c));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    struct RoundingGuard
    {
        int original = std::fegetround();
        ~RoundingGuard()
        {
            std::fesetround(original);
        }
    };
}

PT_TEST(MeanPrecision, integer_running_sums)
{
    for (const unsigned mode : {0U, 1U, 2U, 3U, 4U, 5U, 6U})
    {
        compareMean<std::uint8_t>(placv::PixelType::UInt8, mode);
        compareMean<std::int8_t>(placv::PixelType::Int8, mode);
        compareMean<std::uint16_t>(placv::PixelType::UInt16, mode);
        compareMean<std::int16_t>(placv::PixelType::Int16, mode);
        compareMean<std::uint32_t>(placv::PixelType::UInt32, mode);
        compareMean<std::int32_t>(placv::PixelType::Int32, mode);
    }
}

PT_TEST(MeanPrecision, float_running_sums)
{
    for (const unsigned mode : {0U, 1U, 2U, 4U, 6U, 7U, 8U, 9U})
    {
        compareMean<float>(placv::PixelType::Float32, mode);
    }
}

PT_TEST(MeanPrecision, exceptional_and_double_fallback)
{
    for (const unsigned mode : {0U, 3U, 5U})
    {
        compareMean<float>(placv::PixelType::Float32, mode);
        compareMean<double>(placv::PixelType::Float64, mode);
    }
}

PT_TEST(MeanPrecision, directed_rounding_fallback)
{
    const RoundingGuard guard;
    for (const int mode : {FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO})
    {
        PT_ASSERT_EQ(0, std::fesetround(mode));
        compareMean<std::uint32_t>(placv::PixelType::UInt32, 0);
        compareMean<float>(placv::PixelType::Float32, 0);
    }
}

namespace
{
    template <typename T> void meanReuse()
    {
        placv::Image source(39, 37, placv::pixelTypeOf<T>(), 3);
        std::fill(source.samples<T>().begin(), source.samples<T>().end(), T{77});
        placv::ImageMetadata metadata;
        metadata.bands.resize(3);
        metadata.bands[0].noData = 77.0;
        source.setMetadata(metadata);
        const placv::Image expected = placv::meanBlur(source, 31);
        PT_ASSERT_TRUE(expected.bytes().data() != source.bytes().data());
        placv::Image destination(source.info());
        metadata.attributes["marker"] = "stale";
        destination.setMetadata(metadata);
        const T* storage = destination.samples<T>().data();
        placv::meanBlur(source, destination, 31);
        PT_ASSERT_EQ(storage, destination.samples<T>().data());
        PT_ASSERT_TRUE(destination.metadata().attributes.empty());
        PT_ASSERT_TRUE(destination.metadata().bands.empty());
        for (const T value : destination.samples<T>())
        {
            PT_ASSERT_EQ(T{77}, value);
        }
        PT_ASSERT_TRUE(std::equal(expected.bytes().begin(), expected.bytes().end(), destination.bytes().begin()));
        PT_ASSERT_THROW(placv::meanBlur(source, source, 31), placv::ArgumentError);
        PT_ASSERT_THROW(placv::meanBlur(source, destination, 30), placv::ArgumentError);
        PT_ASSERT_THROW(placv::meanBlur(source, destination, 31, static_cast<placv::BorderMode>(99)), placv::ArgumentError);
        PT_ASSERT_EQ(storage, destination.samples<T>().data());
        for (const T value : destination.samples<T>())
        {
            PT_ASSERT_EQ(T{77}, value);
        }
    }
}

PT_TEST(MeanPrecision, output_reuse_and_validation)
{
    meanReuse<std::uint16_t>();
    meanReuse<float>();
}
