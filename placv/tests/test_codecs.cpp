#include <array>
#include <bit>
#include <cmath>
#include <tuple>

#include "test_support.h"

namespace test
{
    namespace
    {
        std::uint32_t crc(std::span<const std::uint8_t> bytes)
        {
            std::uint32_t value = ~std::uint32_t{0};
            for (auto byte : bytes)
            {
                value ^= byte;
                for (unsigned i = 0; i < 8; ++i)
                {
                    value = (value >> 1) ^ (value & 1 ? 0xEDB88320U : 0);
                }
            }
            return ~value;
        }
        std::vector<std::uint8_t> zlibStored(std::span<const std::uint8_t> bytes)
        {
            require(bytes.size() < 65536, "Test zlib block too large");
            std::vector<std::uint8_t> result{0x78, 0x01, 0x01};
            append(result, bytes.size(), 2);
            append(result, 65535 - bytes.size(), 2);
            result.insert(result.end(), bytes.begin(), bytes.end());
            std::uint32_t a = 1, b = 0;
            for (auto byte : bytes)
            {
                a = (a + byte) % 65521;
                b = (b + a) % 65521;
            }
            append(result, (b << 16) | a, 4, false);
            return result;
        }
        void chunk(std::vector<std::uint8_t>& bytes, const std::string& name, std::span<const std::uint8_t> payload)
        {
            append(bytes, payload.size(), 4, false);
            const auto start = bytes.size();
            text(bytes, name);
            bytes.insert(bytes.end(), payload.begin(), payload.end());
            append(bytes, crc(std::span(bytes).subspan(start)), 4, false);
        }
        std::vector<std::uint8_t> png(unsigned depth,
                                      unsigned type,
                                      std::span<const std::uint8_t> raster,
                                      std::span<const std::uint8_t> transparency = {})
        {
            std::vector<std::uint8_t> result{137, 80, 78, 71, 13, 10, 26, 10}, header;
            append(header, 2, 4, false);
            append(header, 1, 4, false);
            header.insert(header.end(), {static_cast<std::uint8_t>(depth), static_cast<std::uint8_t>(type), 0, 0, 0});
            chunk(result, "IHDR", header);
            if (!transparency.empty())
            {
                chunk(result, "tRNS", transparency);
            }
            chunk(result, "IDAT", zlibStored(raster));
            chunk(result, "IEND", {});
            return result;
        }

        void pngTests(const std::filesystem::path& root)
        {
            const std::array<std::uint8_t, 5> raster{0, 0x01, 0x01, 0xFF, 0xFF};
            const auto path = save(root, "uint16.png", png(16, 0, raster));
            const auto image = placv::readImage(path);
            require(image.pixelType() == placv::PixelType::UInt16 && image.bands() == 1,
                    "PNG did not retain native depth/channels");
            require(image.at<std::uint16_t>(0, 0) == 257 && image.at<std::uint16_t>(1, 0) == 65535,
                    "PNG 16-bit samples were quantized");
            const auto window = placv::readImageWindow(path, {1, 0, 1, 1});
            require(window.at<std::uint16_t>(0, 0) == 65535, "PNG window incorrect");
            placv::ImageReadOptions options;
            options.maxDecodedBytes = 2;
            readError(path, placv::IoErrorCode::ResourceLimit, options);
            const std::array<std::uint8_t, 9> rgba{0, 1, 2, 3, 4, 5, 6, 7, 8};
            const auto alpha = placv::readImage(save(root, "rgba.png", png(8, 6, rgba)));
            require(alpha.bands() == 4 && alpha.at<std::uint8_t>(1, 0, 3) == 8, "PNG alpha lost");
            const std::array<std::uint8_t, 3> gray{0, 12, 13};
            const std::array<std::uint8_t, 2> trns{0, 12};
            const auto transparent = placv::readImage(save(root, "transparent.png", png(8, 0, gray, trns)));
            require(transparent.bands() == 2 && transparent.at<std::uint8_t>(0, 0, 1) == 0 &&
                        transparent.at<std::uint8_t>(1, 0, 1) == 255,
                    "PNG tRNS incorrect");
            auto corrupt = png(16, 0, raster);
            corrupt[29] ^= 1;
            readError(save(root, "crc.png", corrupt), placv::IoErrorCode::InvalidData);
            corrupt = png(16, 0, raster);
            corrupt.resize(corrupt.size() - 5);
            readError(save(root, "truncated.png", corrupt), placv::IoErrorCode::TruncatedData);
        }

        void jpegSegment(std::vector<std::uint8_t>& bytes, unsigned marker, std::span<const std::uint8_t> payload)
        {
            bytes.push_back(255);
            bytes.push_back(static_cast<std::uint8_t>(marker));
            append(bytes, payload.size() + 2, 2, false);
            bytes.insert(bytes.end(), payload.begin(), payload.end());
        }
        std::vector<std::uint8_t> jpeg(bool progressive)
        {
            std::vector<std::uint8_t> result{255, 216}, quant(65, 1);
            quant[0] = 0;
            jpegSegment(result, 0xDB, quant);
            const std::array<std::uint8_t, 9> frame{8, 0, 2, 0, 2, 1, 1, 0x11, 0};
            jpegSegment(result, progressive ? 0xC2 : 0xC0, frame);
            std::vector<std::uint8_t> tables(36, 0);
            tables[1] = 1;
            tables[18] = 0x10;
            tables[19] = 1;
            jpegSegment(result, 0xC4, tables);
            const std::array<std::uint8_t, 6> scan{1, 1, 0, 0, static_cast<std::uint8_t>(progressive ? 0 : 63), 0};
            jpegSegment(result, 0xDA, scan);
            result.push_back(progressive ? 0x7F : 0x3F);
            if (progressive)
            {
                const std::array<std::uint8_t, 6> ac_scan{1, 1, 0, 1, 63, 0};
                jpegSegment(result, 0xDA, ac_scan);
                result.push_back(0x7F);
            }
            result.insert(result.end(), {255, 217});
            return result;
        }
        void jpegTests(const std::filesystem::path& root)
        {
            for (const bool progressive : {false, true})
            {
                const auto data = jpeg(progressive);
                const auto path = save(root, progressive ? "progressive.jpg" : "baseline.jpg", data);
                const auto image = placv::readImage(path);
                require(image.width() == 2 && image.height() == 2 && image.bands() == 1,
                        "JPEG grayscale shape incorrect");
                for (auto value : image.samples<std::uint8_t>())
                {
                    require(value == 128, "JPEG constant-block IDCT incorrect");
                }
                auto corrupt = data;
                corrupt.resize(corrupt.size() - 3);
                readError(save(root, "truncated.jpg", corrupt), placv::IoErrorCode::TruncatedData);
            }
        }

        std::vector<std::uint8_t> tiff(std::span<const std::uint8_t> pixels,
                                       unsigned bits,
                                       unsigned format,
                                       bool little,
                                       bool big,
                                       unsigned compression = 1,
                                       unsigned predictor = 1)
        {
            const std::uint64_t count = 12;
            const auto offset = big ? 16 + 8 + count * 20 + 8 : 8 + 2 + count * 12 + 4;
            std::vector<std::tuple<unsigned, unsigned, std::uint64_t>> tags{{256, 4, 2},
                                                                            {257, 4, 2},
                                                                            {258, 3, bits},
                                                                            {259, 3, compression},
                                                                            {262, 3, 1},
                                                                            {273, 4, offset},
                                                                            {277, 3, 1},
                                                                            {278, 4, 2},
                                                                            {279, 4, pixels.size()},
                                                                            {284, 3, 1},
                                                                            {317, 3, predictor},
                                                                            {339, 3, format}};
            std::vector<std::uint8_t> result;
            text(result, little ? "II" : "MM");
            append(result, big ? 43 : 42, 2, little);
            if (big)
            {
                append(result, 8, 2, little);
                append(result, 0, 2, little);
            }
            append(result, big ? 16 : 8, big ? 8 : 4, little);
            append(result, count, big ? 8 : 2, little);
            for (const auto& [tag, type, value] : tags)
            {
                append(result, tag, 2, little);
                append(result, type, 2, little);
                append(result, 1, big ? 8 : 4, little);
                append(result, value, type == 3 ? 2 : 4, little);
                result.insert(result.end(), (big ? 8 : 4) - (type == 3 ? 2 : 4), 0);
            }
            append(result, 0, big ? 8 : 4, little);
            require(result.size() == offset, "Test TIFF directory offset incorrect");
            result.insert(result.end(), pixels.begin(), pixels.end());
            return result;
        }

        void tiffTests(const std::filesystem::path& root)
        {
            for (const bool little : {false, true})
            {
                for (const bool big : {false, true})
                {
                    std::vector<std::uint8_t> samples;
                    for (auto value : {0U, 0xFFFFFFFFU, 0x80000001U, 42U})
                    {
                        append(samples, value, 4, little);
                    }
                    const auto path = save(root,
                                           "uint32-" + std::to_string(little) + std::to_string(big) + ".tif",
                                           tiff(samples, 32, 1, little, big));
                    const auto image = placv::readImage(path);
                    require(image.pixelType() == placv::PixelType::UInt32 &&
                                image.at<std::uint32_t>(1, 0) == 0xFFFFFFFFU &&
                                image.at<std::uint32_t>(0, 1) == 0x80000001U,
                            "TIFF/BigTIFF lost UInt32 precision or byte order");
                    placv::ImageReadOptions options;
                    options.maxDecodedBytes = 4;
                    const auto window = placv::readImageWindow(path, {0, 1, 1, 1}, options);
                    require(window.at<std::uint32_t>(0, 0) == 0x80000001U, "TIFF direct window incorrect");
                    samples.clear();
                    for (auto value : {-7.5F,
                                       0.125F,
                                       std::numeric_limits<float>::quiet_NaN(),
                                       std::numeric_limits<float>::infinity()})
                    {
                        append(samples, std::bit_cast<std::uint32_t>(value), 4, little);
                    }
                    const auto floats = placv::readImage(save(root, "float.tif", tiff(samples, 32, 3, little, big)));
                    require(floats.at<float>(0, 0) == -7.5F && std::isnan(floats.at<float>(0, 1)) &&
                                std::isinf(floats.at<float>(1, 1)),
                            "TIFF float values changed");
                    samples.clear();
                    for (auto value : {0x8000U, 0xFFFFU, 0U, 32767U})
                    {
                        append(samples, value, 2, little);
                    }
                    const auto signed_image =
                        placv::readImage(save(root, "signed.tif", tiff(samples, 16, 2, little, big)));
                    require(signed_image.at<std::int16_t>(0, 0) == -32768 && signed_image.at<std::int16_t>(1, 0) == -1,
                            "TIFF signed samples changed");
                }
            }
            const std::array<std::uint8_t, 4> pixels{10, 11, 100, 255};
            auto compressed = zlibStored(pixels);
            auto image = placv::readImage(save(root, "deflate.tif", tiff(compressed, 8, 1, true, false, 8)));
            require(image.at<std::uint8_t>(1, 1) == 255, "TIFF Deflate failed");
            const std::array<std::uint8_t, 5> packed{3, 10, 11, 100, 255};
            image = placv::readImage(save(root, "packbits.tif", tiff(packed, 8, 1, true, false, 32773)));
            require(image.at<std::uint8_t>(1, 0) == 11, "TIFF PackBits failed");
            std::vector<std::uint8_t> lzw;
            unsigned pending = 0, bit_count = 0;
            for (auto code : {256U, 10U, 11U, 100U, 255U, 257U})
            {
                pending = (pending << 9) | code;
                bit_count += 9;
                while (bit_count >= 8)
                {
                    bit_count -= 8;
                    lzw.push_back(static_cast<std::uint8_t>(pending >> bit_count));
                }
            }
            if (bit_count)
            {
                lzw.push_back(static_cast<std::uint8_t>(pending << (8 - bit_count)));
            }
            image = placv::readImage(save(root, "lzw.tif", tiff(lzw, 8, 1, true, false, 5)));
            require(image.at<std::uint8_t>(0, 1) == 100, "TIFF LZW failed");
            std::vector<std::uint8_t> differences;
            for (auto value : {0x80000000U, 1U, 0xFFFFFFFFU, 1U})
            {
                append(differences, value, 4);
            }
            image = placv::readImage(save(root, "predictor.tif", tiff(differences, 32, 1, true, false, 1, 2)));
            require(image.at<std::uint32_t>(1, 0) == 0x80000001U && image.at<std::uint32_t>(1, 1) == 0,
                    "TIFF 32-bit predictor wrap failed");
            const auto unsupported = save(root, "unsupported.tif", tiff(pixels, 8, 1, true, false, 7));
            readError(unsupported, placv::IoErrorCode::UnsupportedFormat);
        }
    } // namespace

    void codecTests(const std::filesystem::path& root)
    {
        pngTests(root);
        jpegTests(root);
        tiffTests(root);
    }
} // namespace test
