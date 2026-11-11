#include <algorithm>
#include <cmath>
#include <limits>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;

        void sameLayout(ConstImageView source, const Image& result)
        {
            require(source.width() == result.width() && source.height() == result.height() &&
                        source.bands() == result.bands() && source.pixelType() == result.pixelType(),
                    "Writing changed image dimensions/type/bands");
        }
        template <typename T> void typedRoundTrips(const std::filesystem::path& root)
        {
            Image parent(6, 5, pixelTypeOf<T>(), 3);
            const ImageView source = parent.view({1, 1, 3, 2});
            for (std::size_t y = 0; y < source.height(); ++y)
            {
                for (std::size_t i = 0; i < source.row<T>(y).size(); ++i)
                {
                    source.row<T>(y)[i] = static_cast<T>(3 * i + y);
                }
            }
            if constexpr (std::is_floating_point_v<T>)
            {
                source.at<T>(0, 0, 0) = -T{0};
                source.at<T>(1, 0, 1) = std::numeric_limits<T>::quiet_NaN();
                source.at<T>(2, 0, 2) = -std::numeric_limits<T>::infinity();
            }
            else if constexpr (std::is_signed_v<T>)
            {
                source.at<T>(0, 0, 0) = T{-7};
            }
            else
            {
                source.at<T>(2, 1, 2) = std::numeric_limits<T>::max();
            }
            const std::string prefix = pixelTypeName(pixelTypeOf<T>());
            for (const ByteOrder order : {ByteOrder::LittleEndian, ByteOrder::BigEndian})
            {
                ImageWriteOptions options;
                options.byteOrder = order;
                for (const bool big : {false, true})
                {
                    options.forceBigTiff = big;
                    const std::filesystem::path path =
                        root /
                        (prefix + (order == ByteOrder::LittleEndian ? "-le" : "-be") + (big ? "-big.tif" : ".tif"));
                    writeImage(path, source, options);
                    const Image restored = readImage(path);
                    sameLayout(source, restored);
                    for (std::size_t y = 0; y < source.height(); ++y)
                    {
                        const std::span<const std::byte> expected = std::as_bytes(source.row<T>(y));
                        const std::span<const std::byte> actual = std::as_bytes(restored.row<T>(y));
                        require(std::equal(expected.begin(), expected.end(), actual.begin()),
                                "TIFF endian/BigTIFF/ROI round trip changed scalar bits");
                    }
                }
                for (const RawLayout layout :
                     {RawLayout::PixelInterleaved, RawLayout::BandSequential, RawLayout::LineInterleaved})
                {
                    options.rawLayout = layout;
                    const std::filesystem::path path = root / (prefix + "-" + std::to_string(static_cast<int>(order)) +
                                                               "-" + std::to_string(static_cast<int>(layout)) + ".raw");
                    writeImage(path, source, options);
                    ImageReadOptions read_options;
                    RawImageOptions raw;
                    raw.info = source.info();
                    raw.byteOrder = order;
                    raw.layout = layout;
                    read_options.raw = raw;
                    const Image restored = readImage(path, read_options);
                    for (std::size_t y = 0; y < source.height(); ++y)
                    {
                        const std::span<const std::byte> expected = std::as_bytes(source.row<T>(y));
                        const std::span<const std::byte> actual = std::as_bytes(restored.row<T>(y));
                        require(std::equal(expected.begin(), expected.end(), actual.begin()),
                                "RAW endian/layout/ROI round trip changed scalar bits");
                    }
                }
            }
        }

        void pngPnmBmp(const std::filesystem::path& root)
        {
            for (const PixelType type : {PixelType::UInt8, PixelType::UInt16})
            {
                for (std::size_t bands = 1; bands <= 4; ++bands)
                {
                    Image image(7, 3, type, bands);
                    if (type == PixelType::UInt8)
                    {
                        for (std::size_t i = 0; i < image.samples<std::uint8_t>().size(); ++i)
                        {
                            image.samples<std::uint8_t>()[i] = static_cast<std::uint8_t>(3 * i);
                        }
                    }
                    else
                    {
                        for (std::size_t i = 0; i < image.samples<std::uint16_t>().size(); ++i)
                        {
                            image.samples<std::uint16_t>()[i] = static_cast<std::uint16_t>(509 * i);
                        }
                    }
                    const std::filesystem::path png =
                        root / (std::string(pixelTypeName(type)) + "-b" + std::to_string(bands) + ".png");
                    writeImage(png, image);
                    const Image restored = readImage(png);
                    require(std::equal(image.bytes().begin(), image.bytes().end(), restored.bytes().begin()),
                            "PNG round trip lost bit depth, alpha or channel order");
                    if (bands == 1 || bands == 3)
                    {
                        const std::filesystem::path pnm =
                            root / (std::string(pixelTypeName(type)) + (bands == 1 ? ".pgm" : ".ppm"));
                        writeImage(pnm, image);
                        const Image pnm_image = readImage(pnm);
                        require(std::equal(image.bytes().begin(), image.bytes().end(), pnm_image.bytes().begin()),
                                "PNM round trip changed precision/byte order");
                        if (type == PixelType::UInt8)
                        {
                            const std::filesystem::path bmp = root / ("b" + std::to_string(bands) + ".bmp");
                            writeImage(bmp, image);
                            const Image bmp_image = readImage(bmp);
                            sameLayout(image, bmp_image);
                            require(std::equal(image.bytes().begin(), image.bytes().end(), bmp_image.bytes().begin()),
                                    "BMP row padding/orientation/channel order is incorrect");
                        }
                    }
                }
            }
            Image wide(9000, 1, PixelType::UInt16, 4);
            std::fill(wide.samples<std::uint16_t>().begin(), wide.samples<std::uint16_t>().end(), std::uint16_t{65000});
            writeImage(root / "multiple-deflate-blocks.png", wide);
            const Image restored = readImage(root / "multiple-deflate-blocks.png");
            require(std::equal(wide.bytes().begin(), wide.bytes().end(), restored.bytes().begin()),
                    "PNG stored DEFLATE/IDAT splitting is incorrect");
            Image binary(9, 2);
            binary.at<std::uint8_t>(0, 0) = 255;
            binary.at<std::uint8_t>(8, 1) = 255;
            writeImage(root / "bitmap.pbm", binary);
            const Image pbm = readImage(root / "bitmap.pbm");
            require(std::equal(binary.bytes().begin(), binary.bytes().end(), pbm.bytes().begin()),
                    "PBM bit packing is incorrect");
        }

        void jpegStress(const std::filesystem::path& root)
        {
            for (const int quality : {1, 50, 100})
            {
                for (const std::size_t bands : {std::size_t{1}, std::size_t{3}})
                {
                    Image source(23, 19, PixelType::UInt8, bands);
                    std::uint32_t state = 1234567;
                    for (std::uint8_t& sample : source.samples<std::uint8_t>())
                    {
                        state = state * 1664525U + 1013904223U;
                        sample = static_cast<std::uint8_t>(state >> 24);
                    }
                    const std::string name = "noise-b" + std::to_string(bands) + "-q" + std::to_string(quality);
                    writeImage(root / (name + ".tif"), source);
                    ImageWriteOptions options;
                    options.jpegQuality = quality;
                    writeImage(root / (name + ".jpg"), source, options);
                    const Image decoded = readImage(root / (name + ".jpg"));
                    sameLayout(source, decoded);
                    if (quality == 100)
                    {
                        for (std::size_t i = 0; i < source.byteCount(); ++i)
                        {
                            require(std::abs(static_cast<int>(source.samples<std::uint8_t>()[i]) -
                                             decoded.samples<std::uint8_t>()[i]) <= 4,
                                    "High-frequency JPEG quality-100 reconstruction exceeds tolerance");
                        }
                    }
                }
            }
            Image pixel(1, 1, PixelType::UInt8, 3);
            std::fill(pixel.samples<std::uint8_t>().begin(), pixel.samples<std::uint8_t>().end(), std::uint8_t{255});
            writeImage(root / "singleton.jpg", pixel);
            const Image restored = readImage(root / "singleton.jpg");
            require(restored.at<std::uint8_t>(0, 0, 0) == 255, "JPEG singleton block-edge replication failed");
        }

        void pfmJpegAndErrors(const std::filesystem::path& root)
        {
            Image floating(5, 3, PixelType::Float32, 3);
            for (std::size_t i = 0; i < floating.samples<float>().size(); ++i)
            {
                floating.samples<float>()[i] = static_cast<float>(i) - .5f;
            }
            for (const ByteOrder order : {ByteOrder::LittleEndian, ByteOrder::BigEndian})
            {
                ImageWriteOptions options;
                options.byteOrder = order;
                const std::filesystem::path path = root / (order == ByteOrder::LittleEndian ? "little.pfm" : "big.pfm");
                writeImage(path, floating, options);
                const Image restored = readImage(path);
                require(std::equal(floating.bytes().begin(), floating.bytes().end(), restored.bytes().begin()),
                        "PFM row order/endian conversion changed floating point pixels");
            }
            for (const std::size_t bands : {std::size_t{1}, std::size_t{3}})
            {
                Image color(17, 11, PixelType::UInt8, bands);
                for (std::size_t y = 0; y < color.height(); ++y)
                {
                    for (std::size_t x = 0; x < color.width(); ++x)
                    {
                        for (std::size_t c = 0; c < bands; ++c)
                        {
                            color.at<std::uint8_t>(x, y, c) = static_cast<std::uint8_t>(10 + 7 * x + 3 * y + 20 * c);
                        }
                    }
                }
                ImageWriteOptions options;
                options.jpegQuality = 100;
                const std::filesystem::path path = root / ("b" + std::to_string(bands) + ".jpg");
                writeImage(path, color, options);
                const Image restored = readImage(path);
                sameLayout(color, restored);
                for (std::size_t i = 0; i < color.samples<std::uint8_t>().size(); ++i)
                {
                    require(std::abs(static_cast<int>(color.samples<std::uint8_t>()[i]) -
                                     restored.samples<std::uint8_t>()[i]) <= 2,
                            "JPEG DCT/Huffman/color conversion error exceeds quality-100 tolerance");
                }
            }
            const std::filesystem::path protected_path = root / "invalid.png";
            save(root, "invalid.png", std::array<std::uint8_t, 3>{1, 2, 3});
            try
            {
                writeImage(protected_path, floating);
                require(false, "Float32 PNG should be rejected");
            }
            catch (const ImageWriteError& error)
            {
                require(error.path() == protected_path && error.code() == IoErrorCode::UnsupportedFormat,
                        "Writer error must retain path and category");
            }
            require(std::filesystem::file_size(protected_path) == 3,
                    "Unsupported output must not truncate existing files");
            throws<ImageWriteError>([&] { writeImage(root / "unknown.xyz", floating); });
            throws<ImageWriteError>([&] { writeImage(root / "absent-parent" / "image.pfm", floating); });
        }
    } // namespace

    void writerTests(const std::filesystem::path& root)
    {
        typedRoundTrips<std::uint8_t>(root);
        typedRoundTrips<std::int8_t>(root);
        typedRoundTrips<std::uint16_t>(root);
        typedRoundTrips<std::int16_t>(root);
        typedRoundTrips<std::uint32_t>(root);
        typedRoundTrips<std::int32_t>(root);
        typedRoundTrips<float>(root);
        typedRoundTrips<double>(root);
        pngPnmBmp(root);
        jpegStress(root);
        pfmJpegAndErrors(root);
    }
} // namespace test
