#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <type_traits>

#include "platest_support.h"

namespace
{
    template <typename T> void samePixels(placv::ConstImageView actual, placv::ConstImageView expected)
    {
        PT_ASSERT_EQ(expected.width(), actual.width());
        PT_ASSERT_EQ(expected.height(), actual.height());
        PT_ASSERT_EQ(expected.bands(), actual.bands());
        PT_ASSERT_EQ(expected.pixelType(), actual.pixelType());
        for (std::size_t y = 0; y < actual.height(); ++y)
        {
            const std::span<const T> left = actual.row<T>(y);
            const std::span<const T> right = expected.row<T>(y);
            for (std::size_t i = 0; i < left.size(); ++i)
            {
                if constexpr (std::is_floating_point_v<T>)
                {
                    if (std::isnan(right[i]))
                    {
                        PT_ASSERT_TRUE(std::isnan(left[i]));
                    }
                    else
                    {
                        using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
                        PT_ASSERT_EQ(std::bit_cast<Bits>(right[i]), std::bit_cast<Bits>(left[i]));
                    }
                }
                else
                {
                    PT_ASSERT_EQ(right[i], left[i]);
                }
            }
        }
    }

    void filter(placv::ConstImageView source, placv::Image& output, bool gaussian,
                std::size_t kernel, placv::BorderMode border)
    {
        if (gaussian)
        {
            placv::gaussianBlur(source, output, kernel, 1.2, border);
        }
        else
        {
            placv::meanBlur(source, output, kernel, border);
        }
    }

    void filter(placv::ConstImageView source, placv::ImageView output, bool gaussian,
                std::size_t kernel, placv::BorderMode border)
    {
        if (gaussian)
        {
            placv::gaussianBlur(source, output, kernel, 1.2, border);
        }
        else
        {
            placv::meanBlur(source, output, kernel, border);
        }
    }

    template <typename T> void tiledCase(bool gaussian, bool exceptional = false)
    {
        const std::filesystem::path root = test::platestData(gaussian ? "tiled_gaussian" : "tiled_mean");
        const std::array<placv::Size, 3> shapes{{{37, 35}, {3, 2}, {1, 9}}};
        for (const placv::Size shape : shapes)
        {
            for (const std::size_t bands : {1U, 3U})
            {
                placv::Image original(shape.width, shape.height, placv::pixelTypeOf<T>(), bands);
                for (std::size_t i = 0; i < original.samples<T>().size(); ++i)
                {
                    if constexpr (std::is_floating_point_v<T>)
                    {
                        original.samples<T>()[i] = static_cast<T>(static_cast<int>((i * 113) % 8193) - 4096) * T{0.25};
                    }
                    else
                    {
                        original.samples<T>()[i] = static_cast<T>(i % 97);
                    }
                }
                original.at<T>(0, 0) = T{17}; // Real NoData sample deliberately participates in ordinary filters.
                if constexpr (std::is_floating_point_v<T>)
                {
                    if (exceptional)
                    {
                        original.at<T>(shape.width / 2, shape.height / 2) = std::numeric_limits<T>::quiet_NaN();
                        original.at<T>(shape.width - 1, shape.height - 1) = std::numeric_limits<T>::infinity();
                    }
                }
                placv::ImageMetadata metadata;
                metadata.bands.resize(bands);
                for (placv::BandMetadata& band : metadata.bands)
                {
                    band.noData = 17;
                }
                placv::GeoTiffMetadata geo;
                geo.modelPixelScale = {2, 3, 0};
                geo.modelTiepoints = {0, 0, 0, 100, 200, 0};
                geo.keyDirectory = {1, 1, 0, 1, 1025, 0, 1, 1};
                metadata.geoTiff = geo;
                original.setMetadata(metadata);
                const std::filesystem::path path = root / "source.tif";
                placv::writeImage(path, original);
                const placv::Image full = placv::readImage(path);
                for (const std::size_t kernel : {5U, 31U})
                {
                    const std::size_t radius = kernel / 2;
                    for (const placv::BorderMode border : {placv::BorderMode::Reflect101, placv::BorderMode::Replicate})
                    {
                        placv::Image expected;
                        filter(full, expected, gaussian, kernel, border);
                        const std::array<placv::Size, 2> tiles = shape.width == 37
                            ? std::array<placv::Size, 2>{{{11, 9}, {64, 64}}}
                            : std::array<placv::Size, 2>{{{1, 1}, {2, 3}}};
                        for (const placv::Size step : tiles)
                        {
                            PT_SCOPED_TRACE("dtype=" << placv::pixelTypeName(full.pixelType()) << "; shape="
                                << shape.width << 'x' << shape.height << "; bands=" << bands << "; kernel=" << kernel
                                << "; tile=" << step.width << 'x' << step.height << "; border=" << static_cast<int>(border));
                            placv::ImageInfo maximum = full.info();
                            maximum.width = std::min(shape.width, step.width + 2 * radius);
                            maximum.height = std::min(shape.height, step.height + 2 * radius);
                            placv::ImageReadOptions options;
                            options.maxDecodedBytes = maximum.byteCount();
                            placv::ImageReader reader(path, options);
                            if (options.maxDecodedBytes < full.byteCount())
                            {
                                PT_ASSERT_THROW_CHECK(reader.read(), placv::ImageReadError,
                                    [](const placv::ImageReadError& error) -> void
                                    {
                                        PT_EXPECT_EQ(placv::IoErrorCode::ResourceLimit, error.code());
                                    });
                            }
                            placv::Image stitched(full.info());
                            placv::Image tile;
                            placv::Image filtered;
                            for (std::size_t y = 0; y < shape.height; y += step.height)
                            {
                                for (std::size_t x = 0; x < shape.width; x += step.width)
                                {
                                    const std::size_t width = std::min(step.width, shape.width - x);
                                    const std::size_t height = std::min(step.height, shape.height - y);
                                    const std::size_t left = x - std::min(x, radius);
                                    const std::size_t top = y - std::min(y, radius);
                                    const std::size_t right = x + width + std::min(radius, shape.width - x - width);
                                    const std::size_t bottom = y + height + std::min(radius, shape.height - y - height);
                                    const placv::ImageRegion window{left, top, right - left, bottom - top};
                                    PT_SCOPED_TRACE("tile origin=" << x << ',' << y << "; window="
                                        << left << ',' << top << ',' << window.width << ',' << window.height);
                                    placv::ImageInfo tile_info = full.info();
                                    tile_info.width = window.width;
                                    tile_info.height = window.height;
                                    const bool reuse_read = tile.info() == tile_info;
                                    const std::byte* read_storage = tile.bytes().data();
                                    reader.readWindow(tile, window);
                                    if (reuse_read)
                                    {
                                        PT_ASSERT_EQ(read_storage, tile.bytes().data());
                                    }
                                    PT_ASSERT_TRUE(tile.metadata().geoTiff.has_value());
                                    PT_ASSERT_EQ(-static_cast<double>(left), tile.metadata().geoTiff->modelTiepoints[0]);
                                    PT_ASSERT_EQ(-static_cast<double>(top), tile.metadata().geoTiff->modelTiepoints[1]);
                                    PT_ASSERT_EQ(100.0, tile.metadata().geoTiff->modelTiepoints[3]);
                                    PT_ASSERT_EQ(200.0, tile.metadata().geoTiff->modelTiepoints[4]);
                                    PT_ASSERT_EQ(17.0, *tile.metadata().bands[0].noData);
                                    const bool reuse_filter = filtered.info() == tile.info();
                                    const std::byte* filter_storage = filtered.bytes().data();
                                    filter(tile, filtered, gaussian, kernel, border);
                                    if (reuse_filter)
                                    {
                                        PT_ASSERT_EQ(filter_storage, filtered.bytes().data());
                                    }
                                    PT_ASSERT_FALSE(filtered.metadata().geoTiff.has_value());
                                    PT_ASSERT_TRUE(filtered.metadata().bands.empty());
                                    // Exercise offset, non-contiguous source and destination views as well.
                                    placv::Image padded(tile.width() + 3, tile.height() + 2, tile.pixelType(), bands);
                                    placv::Image output(tile.width() + 4, tile.height() + 2, tile.pixelType(), bands);
                                    const placv::ImageView input_roi = padded.view({1, 1, tile.width(), tile.height()});
                                    const placv::ImageView output_roi = output.view({2, 1, tile.width(), tile.height()});
                                    for (std::size_t row = 0; row < tile.height(); ++row)
                                    {
                                        std::copy(tile.row<T>(row).begin(), tile.row<T>(row).end(), input_roi.row<T>(row).begin());
                                    }
                                    filter(input_roi, output_roi, gaussian, kernel, border);
                                    samePixels<T>(output_roi, filtered.view());
                                    for (std::size_t row = 0; row < height; ++row)
                                    {
                                        const std::span<const T> source_row = output_roi.row<T>(y - top + row);
                                        const std::span<T> target_row = stitched.row<T>(y + row);
                                        std::copy_n(source_row.begin() + (x - left) * bands, width * bands,
                                                    target_row.begin() + x * bands);
                                    }
                                }
                            }
                            samePixels<T>(stitched.view(), expected.view());
                            const std::filesystem::path result = root / "processed.tif";
                            placv::writeImage(result, stitched);
                            const placv::Image restored = placv::readImage(result);
                            samePixels<T>(restored.view(), expected.view());
                            PT_ASSERT_FALSE(restored.metadata().geoTiff.has_value());
                        }
                    }
                }
            }
        }
    }
}

PT_TEST(TiledWorkflow, gaussian_disk_windows)
{
    tiledCase<std::uint8_t>(true);
    tiledCase<std::int8_t>(true);
    tiledCase<std::uint16_t>(true);
    tiledCase<std::int16_t>(true);
    tiledCase<std::uint32_t>(true);
    tiledCase<std::int32_t>(true);
    tiledCase<float>(true);
    tiledCase<double>(true);
}

PT_TEST(TiledWorkflow, mean_disk_windows)
{
    tiledCase<std::uint8_t>(false);
    tiledCase<std::int8_t>(false);
    tiledCase<std::uint16_t>(false);
    tiledCase<std::int16_t>(false);
    tiledCase<std::uint32_t>(false);
    tiledCase<std::int32_t>(false);
    tiledCase<float>(false);
    tiledCase<double>(false);
}

PT_TEST(TiledWorkflow, exceptional_pixels)
{
    tiledCase<float>(true, true);
    tiledCase<float>(false, true);
}
