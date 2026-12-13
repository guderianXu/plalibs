#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

#include "platest_support.h"

namespace
{
    std::size_t borderIndex(int position, int size, placv::BorderMode border)
    {
        if (size == 1)
        {
            return 0;
        }
        if (border == placv::BorderMode::Replicate)
        {
            return static_cast<std::size_t>(std::clamp(position, 0, size - 1));
        }
        while (position < 0 || position >= size)
        {
            position = position < 0 ? -position : 2 * size - 2 - position;
        }
        return static_cast<std::size_t>(position);
    }

    template <typename T> void sameSample(T actual, T expected)
    {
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

    template <typename T> T extreme(T a, T b, bool dilating)
    {
        if constexpr (std::is_floating_point_v<T>)
        {
            if (std::isnan(a) || std::isnan(b))
            {
                return std::numeric_limits<T>::quiet_NaN();
            }
        }
        return dilating ? std::max(a, b) : std::min(a, b);
    }

    template <typename T> void morphologyReference()
    {
        for (const placv::Size shape : {placv::Size{19, 17}, placv::Size{1, 3}, placv::Size{2, 1}})
        {
            placv::Image parent(shape.width + 3, shape.height + 2, placv::pixelTypeOf<T>(), 3);
            const placv::ImageView source = parent.view({1, 1, shape.width, shape.height});
            for (std::size_t y = 0; y < shape.height; ++y)
            {
                for (std::size_t i = 0; i < source.row<T>(y).size(); ++i)
                {
                    const std::size_t seed = i * 113 + y * 83;
                    if constexpr (std::is_floating_point_v<T>)
                    {
                        const std::array<T, 8> values{T{0}, -T{0}, T{1}, -T{1},
                            std::numeric_limits<T>::quiet_NaN(), std::numeric_limits<T>::infinity(),
                            -std::numeric_limits<T>::infinity(), std::numeric_limits<T>::denorm_min()};
                        source.row<T>(y)[i] = values[seed % values.size()];
                    }
                    else
                    {
                        source.row<T>(y)[i] = seed % 3 == 0 ? std::numeric_limits<T>::lowest()
                            : seed % 3 == 1 ? std::numeric_limits<T>::max() : static_cast<T>(seed % 97);
                    }
                }
            }
            for (const std::size_t kernel : {1U, 7U, 15U, 31U})
            {
                const int radius = static_cast<int>(kernel / 2);
                for (const placv::BorderMode border : {placv::BorderMode::Reflect101, placv::BorderMode::Replicate})
                {
                    for (const bool dilating : {false, true})
                    {
                        PT_SCOPED_TRACE("morph dtype=" << placv::pixelTypeName(source.pixelType()) << "; kernel="
                            << kernel << "; shape=" << shape.width << 'x' << shape.height << "; dilate=" << dilating);
                        placv::Image horizontal(source.info());
                        placv::Image expected(source.info());
                        for (std::size_t y = 0; y < shape.height; ++y)
                        {
                            for (std::size_t x = 0; x < shape.width; ++x)
                            {
                                for (std::size_t c = 0; c < 3; ++c)
                                {
                                    T value = source.at<T>(x, y, c);
                                    for (int dx = -radius; dx <= radius; ++dx)
                                    {
                                        value = extreme(value, source.at<T>(borderIndex(static_cast<int>(x) + dx,
                                            static_cast<int>(shape.width), border), y, c), dilating);
                                    }
                                    horizontal.at<T>(x, y, c) = value;
                                }
                            }
                        }
                        for (std::size_t y = 0; y < shape.height; ++y)
                        {
                            for (std::size_t x = 0; x < shape.width; ++x)
                            {
                                for (std::size_t c = 0; c < 3; ++c)
                                {
                                    T value = horizontal.at<T>(x, y, c);
                                    for (int dy = -radius; dy <= radius; ++dy)
                                    {
                                        value = extreme(value, horizontal.at<T>(x, borderIndex(static_cast<int>(y) + dy,
                                            static_cast<int>(shape.height), border), c), dilating);
                                    }
                                    expected.at<T>(x, y, c) = value;
                                }
                            }
                        }
                        placv::Image destination(parent.info());
                        const placv::ImageView roi = destination.view({1, 1, shape.width, shape.height});
                        placv::morphology(source, roi, dilating ? placv::MorphOperation::Dilate : placv::MorphOperation::Erode,
                            kernel, placv::MorphShape::Rectangle, 1, border);
                        for (std::size_t y = 0; y < shape.height; ++y)
                        {
                            for (std::size_t i = 0; i < roi.row<T>(y).size(); ++i)
                            {
                                sameSample(roi.row<T>(y)[i], expected.row<T>(y)[i]);
                            }
                        }
                        placv::morphology(source, roi, placv::MorphOperation::Erode, kernel,
                                          placv::MorphShape::Rectangle, 0, border);
                        for (std::size_t y = 0; y < shape.height; ++y)
                        {
                            for (std::size_t i = 0; i < roi.row<T>(y).size(); ++i)
                            {
                                sameSample(roi.row<T>(y)[i], source.row<T>(y)[i]);
                            }
                        }
                    }
                }
            }
        }
    }

    template <typename T> void adaptiveReference()
    {
        for (const placv::Size size : {placv::Size{23, 19}, placv::Size{1, 1}, placv::Size{2, 3}})
        {
            placv::Image parent(size.width + 2, size.height + 2, placv::pixelTypeOf<T>());
            const placv::ImageView source = parent.view({1, 1, size.width, size.height});
            for (std::size_t y = 0; y < size.height; ++y)
            {
                for (std::size_t x = 0; x < size.width; ++x)
                {
                    source.at<T>(x, y) = (x + y) % 5 == 0 ? std::numeric_limits<T>::max()
                        : static_cast<T>((x * 79 + y * 113) % 251);
                }
            }
            const placv::Image floating = placv::convertTo(source, placv::PixelType::Float64);
            for (const std::size_t kernel : {3U, 7U, 31U})
            {
                for (const placv::AdaptiveMethod method : {placv::AdaptiveMethod::Mean, placv::AdaptiveMethod::Gaussian})
                {
                    const double sigma = .3 * ((static_cast<double>(kernel) - 1) * .5 - 1) + .8;
                    const placv::Image local = method == placv::AdaptiveMethod::Mean
                        ? placv::meanBlur(floating, kernel, placv::BorderMode::Replicate)
                        : placv::gaussianBlur(floating, kernel, sigma, placv::BorderMode::Replicate);
                    const double critical = static_cast<double>(source.at<T>(0, 0)) - local.at<double>(0, 0);
                    for (const double offset : {0.0, -1.0, 1.0, critical,
                        std::nextafter(critical, -std::numeric_limits<double>::infinity()),
                        std::nextafter(critical, std::numeric_limits<double>::infinity())})
                    {
                        for (const placv::ThresholdMode mode : {placv::ThresholdMode::Binary, placv::ThresholdMode::BinaryInverse})
                        {
                            placv::Image output(parent.info());
                            const placv::ImageView roi = output.view({1, 1, size.width, size.height});
                            placv::adaptiveThreshold(source, roi, kernel, offset, method, 123.0, mode);
                            for (std::size_t y = 0; y < size.height; ++y)
                            {
                                for (std::size_t x = 0; x < size.width; ++x)
                                {
                                    const bool greater = static_cast<double>(source.at<T>(x, y)) > local.at<double>(x, y) - offset;
                                    PT_ASSERT_EQ((greater == (mode == placv::ThresholdMode::Binary)) ? T{123} : T{}, roi.at<T>(x, y));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

PT_TEST(OperatorOptimization, morphology_reference)
{
    morphologyReference<std::uint8_t>();
    morphologyReference<std::int8_t>();
    morphologyReference<std::uint16_t>();
    morphologyReference<std::int16_t>();
    morphologyReference<std::uint32_t>();
    morphologyReference<std::int32_t>();
    morphologyReference<float>();
    morphologyReference<double>();
}

PT_TEST(OperatorOptimization, adaptive_reference)
{
    adaptiveReference<std::uint8_t>();
    adaptiveReference<std::uint16_t>();
}

PT_TEST(OperatorOptimization, byte_median_reference)
{
    for (const placv::Size size : {placv::Size{21, 13}, placv::Size{1, 1}, placv::Size{2, 3}})
    {
        placv::Image parent(size.width + 2, size.height + 2, placv::PixelType::UInt8, 3);
        const placv::ImageView source = parent.view({1, 1, size.width, size.height});
        for (std::size_t y = 0; y < size.height; ++y)
        {
            for (std::size_t i = 0; i < source.row<std::uint8_t>(y).size(); ++i)
            {
                source.row<std::uint8_t>(y)[i] = static_cast<std::uint8_t>((i * 113 + y * 37) % 256);
            }
        }
        for (const std::size_t kernel : {7U, 15U, 31U})
        {
            const int radius = static_cast<int>(kernel / 2);
            for (const placv::BorderMode border : {placv::BorderMode::Replicate, placv::BorderMode::Reflect101})
            {
                placv::Image output(parent.info());
                const placv::ImageView roi = output.view({1, 1, size.width, size.height});
                placv::medianBlur(source, roi, kernel, border);
                std::vector<std::uint8_t> values(kernel * kernel);
                for (std::size_t y = 0; y < size.height; ++y)
                {
                    for (std::size_t x = 0; x < size.width; ++x)
                    {
                        for (std::size_t c = 0; c < 3; ++c)
                        {
                            std::size_t index = 0;
                            for (int dy = -radius; dy <= radius; ++dy)
                            {
                                for (int dx = -radius; dx <= radius; ++dx)
                                {
                                    values[index++] = source.at<std::uint8_t>(
                                        borderIndex(static_cast<int>(x) + dx, static_cast<int>(size.width), border),
                                        borderIndex(static_cast<int>(y) + dy, static_cast<int>(size.height), border), c);
                                }
                            }
                            std::sort(values.begin(), values.end());
                            PT_ASSERT_EQ(values[values.size() / 2], roi.at<std::uint8_t>(x, y, c));
                        }
                    }
                }
            }
        }
    }
}

namespace
{
    double referenceFold(double coordinate, std::size_t size, placv::BorderMode border)
    {
        const double last = static_cast<double>(size - 1);
        if (border == placv::BorderMode::Replicate)
        {
            return std::clamp(coordinate, 0.0, last);
        }
        if (border == placv::BorderMode::Reflect101)
        {
            if (size == 1)
            {
                return 0.0;
            }
            const double period = 2 * last;
            coordinate = std::fmod(coordinate, period);
            if (coordinate < 0)
            {
                coordinate += period;
            }
            return coordinate <= last ? coordinate : period - coordinate;
        }
        return coordinate;
    }

    double referenceMix(double a, double b, double weight)
    {
        if (weight == 0.0)
        {
            return a;
        }
        if (weight == 1.0)
        {
            return b;
        }
        return std::isfinite(a) && std::isfinite(b) ? std::lerp(a, b, weight) : (1 - weight) * a + weight * b;
    }

    double referencePixel(placv::ConstImageView source, double x, double y, std::size_t c, double background)
    {
        if (x < 0 || y < 0 || x >= static_cast<double>(source.width()) || y >= static_cast<double>(source.height()))
        {
            return background;
        }
        return source.at<double>(static_cast<std::size_t>(x), static_cast<std::size_t>(y), c);
    }

    double referenceSample(placv::ConstImageView source, double x, double y, std::size_t c,
                           const placv::WarpOptions& options)
    {
        if (!std::isfinite(x) || !std::isfinite(y))
        {
            return options.borderValue;
        }
        x = referenceFold(x, source.width(), options.border);
        y = referenceFold(y, source.height(), options.border);
        if (options.interpolation == placv::Interpolation::Nearest)
        {
            return referencePixel(source, std::floor(x + .5), std::floor(y + .5), c, options.borderValue);
        }
        if (x < -1 || y < -1 || x >= static_cast<double>(source.width()) || y >= static_cast<double>(source.height()))
        {
            return options.borderValue;
        }
        const double x0 = std::floor(x), y0 = std::floor(y);
        const double x1 = options.border == placv::BorderMode::Constant ? x0 + 1
            : referenceFold(x0 + 1, source.width(), options.border);
        const double y1 = options.border == placv::BorderMode::Constant ? y0 + 1
            : referenceFold(y0 + 1, source.height(), options.border);
        return referenceMix(
            referenceMix(referencePixel(source, x0, y0, c, options.borderValue),
                         referencePixel(source, x1, y0, c, options.borderValue), x - x0),
            referenceMix(referencePixel(source, x0, y1, c, options.borderValue),
                         referencePixel(source, x1, y1, c, options.borderValue), x - x0), y - y0);
    }

    template <typename T> void tiffRows()
    {
        const std::filesystem::path root = test::platestData("operator_tiff_rows");
        placv::Image source(23, 17, placv::pixelTypeOf<T>(), 3);
        for (std::size_t i = 0; i < source.samples<T>().size(); ++i)
        {
            source.samples<T>()[i] = static_cast<T>(i % 97);
        }
        if constexpr (std::is_floating_point_v<T>)
        {
            source.samples<T>()[4] = -T{0};
            source.samples<T>()[5] = std::numeric_limits<T>::quiet_NaN();
            source.samples<T>()[6] = std::numeric_limits<T>::infinity();
        }
        for (const placv::ByteOrder order : {placv::ByteOrder::LittleEndian, placv::ByteOrder::BigEndian})
        {
            for (const bool big : {false, true})
            {
                placv::ImageWriteOptions write;
                write.byteOrder = order;
                write.forceBigTiff = big;
                const std::filesystem::path path = root / "source.tif";
                placv::writeImage(path, source, write);
                placv::ImageReader reader(path);
                placv::Image output(reader.info());
                const std::byte* storage = output.bytes().data();
                reader.read(output);
                PT_ASSERT_EQ(storage, output.bytes().data());
                PT_ASSERT_TRUE(std::equal(source.bytes().begin(), source.bytes().end(), output.bytes().begin()));
                const placv::ImageRegion region{1, 0, 17, 15};
                reader.readWindow(output, region);
                for (std::size_t y = 0; y < region.height; ++y)
                {
                    const std::span<const T> row = source.row<T>(y);
                    for (std::size_t i = 0; i < output.row<T>(y).size(); ++i)
                    {
                        sameSample(output.row<T>(y)[i], row[3 + i]);
                    }
                }
                placv::ImageReadOptions budget;
                budget.maxInputBytes = source.byteCount() - 1;
                PT_ASSERT_THROW(placv::readImage(path, budget), placv::ImageReadError);
            }
        }
    }
}

PT_TEST(OperatorOptimization, multiband_remap_reference)
{
    for (const std::size_t bands : {1U, 3U, 5U})
    {
        placv::Image parent(9, 7, placv::PixelType::Float64, bands);
        const placv::ImageView source = parent.view({1, 1, 6, 4});
        for (std::size_t y = 0; y < source.height(); ++y)
        {
            for (std::size_t i = 0; i < source.row<double>(y).size(); ++i)
            {
                const std::array<double, 8> values{0.0, -0.0, 1.5, -2.5, 1e100,
                    std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(), -1e100};
                source.row<double>(y)[i] = values[(i + y) % values.size()];
            }
        }
        placv::Image mx(17, 2, placv::PixelType::Float64);
        placv::Image my(17, 2, placv::PixelType::Float64);
        const std::array<double, 17> coordinates{-100.0, -1.5, -1.0, -.5, 0.0, .5, 1.0, 1.25,
            3.0, 3.5, 5.0, 5.5, 6.0, 100.0, 1e100,
            std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()};
        for (std::size_t y = 0; y < 2; ++y)
        {
            for (std::size_t x = 0; x < 17; ++x)
            {
                mx.at<double>(x, y) = coordinates[x];
                my.at<double>(x, y) = coordinates[(x + y * 3) % coordinates.size()];
            }
        }
        for (const placv::Interpolation interpolation : {placv::Interpolation::Nearest, placv::Interpolation::Linear})
        {
            for (const placv::BorderMode border : {placv::BorderMode::Constant, placv::BorderMode::Replicate,
                                                  placv::BorderMode::Reflect101})
            {
                const placv::WarpOptions options{interpolation, border, -17.0};
                placv::Image output(20, 4, placv::PixelType::Float64, bands);
                const placv::ImageView destination = output.view({1, 1, 17, 2});
                placv::remap(source, mx, my, destination, options);
                for (std::size_t y = 0; y < 2; ++y)
                {
                    for (std::size_t x = 0; x < 17; ++x)
                    {
                        for (std::size_t c = 0; c < bands; ++c)
                        {
                            sameSample(destination.at<double>(x, y, c),
                                referenceSample(source, mx.at<double>(x, y), my.at<double>(x, y), c, options));
                        }
                    }
                }
            }
        }
    }
}

PT_TEST(OperatorOptimization, tiff_endian_and_reuse)
{
    tiffRows<std::uint8_t>();
    tiffRows<std::int8_t>();
    tiffRows<std::uint16_t>();
    tiffRows<std::int16_t>();
    tiffRows<std::uint32_t>();
    tiffRows<std::int32_t>();
    tiffRows<float>();
    tiffRows<double>();
}
