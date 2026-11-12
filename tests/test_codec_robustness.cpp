#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

#include "platest_support.h"
#include "test_support.h"

namespace
{
    placv::ImageReadOptions boundedOptions()
    {
        placv::ImageReadOptions options;
        options.maxDecodedBytes = 64 * 1024;
        options.maxHeaderBytes = 64 * 1024;
        options.maxInputBytes = 64 * 1024;
        options.maxWorkingBytes = 1024 * 1024;
        return options;
    }

    std::vector<std::uint8_t> seed(const std::filesystem::path& root, const char* extension,
                                   bool big_tiff = false, bool little = true)
    {
        const std::filesystem::path path = root / (std::string("seed.") + extension);
        placv::Image image({3, 2, 1, placv::PixelType::UInt8, placv::ColorModel::Gray});
        const std::array<std::uint8_t, 6> pixels{0, 1, 127, 128, 254, 255};
        std::copy(pixels.begin(), pixels.end(), image.samples<std::uint8_t>().begin());
        placv::ImageWriteOptions options;
        options.forceBigTiff = big_tiff;
        options.byteOrder = little ? placv::ByteOrder::LittleEndian : placv::ByteOrder::BigEndian;
        placv::writeImage(path, image, options);
        std::ifstream stream(path, std::ios::binary);
        PT_ASSERT_TRUE(stream.good());
        const std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(stream),
                                              std::istreambuf_iterator<char>()};
        PT_ASSERT_FALSE(stream.bad());
        PT_ASSERT_LT(bytes.size(), std::size_t{4096});
        const placv::Image original = placv::readImage(path, boundedOptions());
        PT_ASSERT_EQ(std::size_t{3}, original.width());
        PT_ASSERT_EQ(std::size_t{2}, original.height());
        return bytes;
    }

    void checkError(const placv::ImageReadError& error, const std::filesystem::path& path)
    {
        PT_EXPECT_EQ(path, error.path());
        PT_EXPECT_EQ(placv::ErrorCategory::Io, error.category());
        PT_EXPECT_TRUE(error.code() == placv::IoErrorCode::InvalidData ||
                       error.code() == placv::IoErrorCode::TruncatedData ||
                       error.code() == placv::IoErrorCode::UnsupportedFormat ||
                       error.code() == placv::IoErrorCode::ResourceLimit);
    }

    void prefixes(const std::filesystem::path& root, std::span<const std::uint8_t> bytes)
    {
        for (std::size_t length = 0; length < bytes.size(); ++length)
        {
            PT_SCOPED_TRACE("truncated prefix length=" << length << "/" << bytes.size());
            const std::filesystem::path path = test::save(root, "prefix.bin", bytes.first(length));
            PT_ASSERT_THROW_CHECK(static_cast<void>(placv::readImage(path, boundedOptions())),
                                  placv::ImageReadError,
                                  [&path](const placv::ImageReadError& error) { checkError(error, path); });
        }
    }

    void tryInput(const std::filesystem::path& path)
    {
        const placv::ImageReadOptions options = boundedOptions();
        // A mutation may still be valid. Catch only documented IO errors; other
        // exceptions, assertions, and sanitizer reports must fail the test.
        for (unsigned mode = 0; mode < 3; ++mode)
        {
            PT_SCOPED_TRACE("reader mode=" << mode);
            try
            {
                if (mode == 0)
                {
                    const placv::ImageInfo info = placv::readImageInfo(path, options);
                    info.validate(); // Header-only parsing need not fit the pixel budget.
                }
                else
                {
                    const placv::Image image = mode == 1 ? placv::readImage(path, options)
                        : placv::readImageWindow(path, {0, 0, 1, 1}, options);
                    image.info().validate();
                    PT_ASSERT_LE(image.byteCount(), options.maxDecodedBytes);
                    PT_ASSERT_FALSE(image.empty());
                    if (mode == 2)
                    {
                        PT_EXPECT_EQ(std::size_t{1}, image.width());
                        PT_EXPECT_EQ(std::size_t{1}, image.height());
                    }
                }
            }
            catch (const placv::ImageReadError& error)
            {
                checkError(error, path);
            }
        }
    }

    std::uint32_t be32(std::span<const std::uint8_t> bytes)
    {
        return (std::uint32_t{bytes[0]} << 24) | (std::uint32_t{bytes[1]} << 16) |
               (std::uint32_t{bytes[2]} << 8) | bytes[3];
    }

    void putBe32(std::span<std::uint8_t> bytes, std::uint32_t value)
    {
        for (unsigned i = 0; i < 4; ++i)
        {
            bytes[i] = static_cast<std::uint8_t>(value >> (24 - 8 * i));
        }
    }

    void repairPngCrc(std::vector<std::uint8_t>& bytes)
    {
        std::size_t offset = 8;
        while (offset <= bytes.size() && bytes.size() - offset >= 12)
        {
            const std::size_t length = be32(std::span<const std::uint8_t>(bytes).subspan(offset, 4));
            if (length > bytes.size() - offset - 12)
            {
                return;
            }
            std::uint32_t crc = 0xFFFFFFFFU;
            for (std::size_t i = offset + 4; i < offset + 8 + length; ++i)
            {
                crc ^= bytes[i];
                for (unsigned bit = 0; bit < 8; ++bit)
                {
                    crc = (crc >> 1) ^ ((crc & 1U) != 0 ? 0xEDB88320U : 0U);
                }
            }
            putBe32(std::span<std::uint8_t>(bytes).subspan(offset + 8 + length, 4), ~crc);
            offset += length + 12;
        }
    }

    void mutations(const std::filesystem::path& root, const std::vector<std::uint8_t>& bytes, bool png)
    {
        for (std::size_t offset = 0; offset < bytes.size(); ++offset)
        {
            for (const std::uint8_t mask : {std::uint8_t{1}, std::uint8_t{128}, std::uint8_t{255}})
            {
                PT_SCOPED_TRACE("byte offset=" << offset << "; XOR mask=" << unsigned{mask});
                std::vector<std::uint8_t> changed = bytes;
                changed[offset] ^= mask;
                tryInput(test::save(root, "mutation.bin", changed));
                if (png)
                {
                    // Repair outer CRCs to reach IHDR, filters, zlib/Deflate and
                    // Adler checks rather than stopping at the PNG checksum.
                    repairPngCrc(changed);
                    tryInput(test::save(root, "mutation.bin", changed));
                }
            }
        }
    }
}

PT_TEST(CodecRobustness, png_truncated_prefixes)
{
    const std::filesystem::path root = test::platestData("png_prefixes");
    prefixes(root, seed(root, "png"));
}

PT_TEST(CodecRobustness, jpeg_truncated_prefixes)
{
    const std::filesystem::path root = test::platestData("jpeg_prefixes");
    prefixes(root, seed(root, "jpg"));
}

PT_TEST(CodecRobustness, tiff_truncated_prefixes)
{
    const std::filesystem::path root = test::platestData("tiff_prefixes");
    for (const bool big : {false, true})
    {
        for (const bool little : {false, true})
        {
            PT_SCOPED_TRACE("BigTIFF=" << big << "; little endian=" << little);
            prefixes(root, seed(root, "tif", big, little));
        }
    }
}

PT_TEST(CodecRobustness, png_byte_mutations)
{
    const std::filesystem::path root = test::platestData("png_mutations");
    mutations(root, seed(root, "png"), true);
}

PT_TEST(CodecRobustness, jpeg_byte_mutations)
{
    const std::filesystem::path root = test::platestData("jpeg_mutations");
    mutations(root, seed(root, "jpg"), false);
}

PT_TEST(CodecRobustness, tiff_byte_mutations)
{
    const std::filesystem::path root = test::platestData("tiff_mutations");
    for (const bool big : {false, true})
    {
        for (const bool little : {false, true})
        {
            PT_SCOPED_TRACE("BigTIFF=" << big << "; little endian=" << little);
            mutations(root, seed(root, "tif", big, little), false);
        }
    }
}

PT_TEST(CodecRobustness, decoding_budgets)
{
    const std::filesystem::path root = test::platestData("codec_budgets");
    for (const char* extension : {"png", "jpg", "tif"})
    {
        const std::vector<std::uint8_t> bytes = seed(root, extension);
        const std::filesystem::path path = test::save(root, "budget.bin", bytes);
        for (unsigned limit = 0; limit < 4; ++limit)
        {
            PT_SCOPED_TRACE("format=" << extension << "; budget=" << limit);
            placv::ImageReadOptions options = boundedOptions();
            switch (limit)
            {
            case 0: options.maxDecodedBytes = 1; break;
            case 1: options.maxHeaderBytes = 1; break;
            case 2: options.maxInputBytes = 1; break;
            case 3: options.maxWorkingBytes = 1; break;
            }
            test::readError(path, placv::IoErrorCode::ResourceLimit, options);
            if (limit == 0)
            {
                if (std::string(extension) == "tif")
                {
                    const placv::Image window = placv::readImageWindow(path, {0, 0, 1, 1}, options);
                    PT_EXPECT_EQ(std::size_t{1}, window.byteCount());
                    PT_EXPECT_EQ(0, window.at<std::uint8_t>(0, 0));
                }
                else
                {
                    PT_ASSERT_THROW_CHECK(
                        static_cast<void>(placv::readImageWindow(path, {0, 0, 1, 1}, options)),
                        placv::ImageReadError,
                        [&path](const placv::ImageReadError& error)
                        {
                            PT_EXPECT_EQ(path, error.path());
                            PT_EXPECT_EQ(placv::IoErrorCode::ResourceLimit, error.code());
                        });
                }
            }
        }
    }
}
