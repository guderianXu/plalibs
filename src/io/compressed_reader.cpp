#include <algorithm>
#include <limits>

#include "codecs/decoder.h"
#include "detail/raster.h"

namespace placv::detail::codec
{
    std::uint32_t crc32(std::span<const std::uint8_t> bytes)
    {
        std::uint32_t value = 0xFFFFFFFFU;
        for (const auto byte : bytes)
        {
            value ^= byte;
            for (unsigned bit = 0; bit < 8; ++bit)
            {
                value = (value >> 1) ^ (0xEDB88320U & (0U - (value & 1U)));
            }
        }
        return ~value;
    }
} // namespace placv::detail::codec

namespace placv::detail
{
    Raster parsePng(File& file, const ImageReadOptions& options)
    {
        const auto signature = file.read(0, 8);
        constexpr std::array<std::uint8_t, 8> expected{137, 80, 78, 71, 13, 10, 26, 10};
        if (!std::equal(signature.begin(), signature.end(), expected.begin()))
        {
            file.fail(IoErrorCode::InvalidData, "Invalid PNG signature");
        }
        Raster result;
        result.kind = RasterKind::Png;
        result.metadata.format = "PNG";
        std::uint64_t position = 8;
        unsigned type = 0, depth = 0;
        bool have_header = false, transparency = false;
        for (;;)
        {
            if (position > options.maxHeaderBytes || options.maxHeaderBytes - position < 8)
            {
                file.fail(IoErrorCode::ResourceLimit, "PNG header exceeds maxHeaderBytes");
            }
            const auto chunk = file.read(position, 8);
            const auto length = integer(std::span(chunk).first(4), false);
            const std::string name(reinterpret_cast<const char*>(chunk.data() + 4), 4);
            file.require(position, addOffset(length, 12));
            if (name == "IDAT")
            {
                if (!have_header)
                {
                    file.fail(IoErrorCode::InvalidData, "PNG IDAT precedes IHDR");
                }
                break;
            }
            if (length > options.maxHeaderBytes || addOffset(position, addOffset(length, 12)) > options.maxHeaderBytes)
            {
                file.fail(IoErrorCode::ResourceLimit, "PNG header exceeds maxHeaderBytes");
            }
            const auto data = file.read(position + 4, static_cast<std::size_t>(length + 8));
            if (codec::crc32(std::span(data).first(static_cast<std::size_t>(length + 4))) !=
                integer(std::span(data).last(4), false))
            {
                file.fail(IoErrorCode::InvalidData, "PNG header CRC mismatch");
            }
            if (name == "IHDR")
            {
                if (have_header || position != 8 || length != 13)
                {
                    file.fail(IoErrorCode::InvalidData, "Invalid PNG IHDR");
                }
                result.info.width = static_cast<std::size_t>(integer(std::span(data).subspan(4, 4), false));
                result.info.height = static_cast<std::size_t>(integer(std::span(data).subspan(8, 4), false));
                depth = data[12];
                type = data[13];
                if (data[14] != 0 || data[15] != 0 || data[16] > 1)
                {
                    file.fail(IoErrorCode::UnsupportedFormat, "Unsupported PNG encoding");
                }
                const bool valid = (depth == 8 || (depth == 16 && type != 3) ||
                                    ((depth == 1 || depth == 2 || depth == 4) && (type == 0 || type == 3)));
                if (!valid || (type != 0 && type != 2 && type != 3 && type != 4 && type != 6))
                {
                    file.fail(IoErrorCode::InvalidData, "Invalid PNG color type/bit depth");
                }
                have_header = true;
            }
            else if (!have_header)
            {
                file.fail(IoErrorCode::InvalidData, "PNG first chunk must be IHDR");
            }
            else if (name == "tRNS")
            {
                if (transparency || type == 4 || type == 6 || (type == 0 && length != 2) ||
                    (type == 2 && length != 6) || (type == 3 && (length == 0 || length > 256)))
                {
                    file.fail(IoErrorCode::InvalidData, "Invalid PNG transparency");
                }
                transparency = true;
            }
            else if (name == "IEND")
            {
                file.fail(IoErrorCode::InvalidData, "PNG has no image data");
            }
            position = addOffset(position, length + 12);
        }
        const std::size_t base_bands = type == 0 ? 1 : type == 4 ? 2 : type == 6 ? 4 : 3;
        result.info.bands = base_bands + (transparency ? 1 : 0);
        result.info.pixelType = depth == 16 ? PixelType::UInt16 : PixelType::UInt8;
        result.info.colorModel = result.info.bands == 1   ? ColorModel::Gray
                                 : result.info.bands == 2 ? ColorModel::GrayAlpha
                                 : result.info.bands == 3 ? ColorModel::RGB
                                                          : ColorModel::RGBA;
        result.metadata.attributes["png.bit_depth"] = std::to_string(depth);
        result.info.validate();
        return result;
    }

    Raster parseJpeg(File& file, const ImageReadOptions& options)
    {
        std::uint64_t position = 2;
        for (;;)
        {
            if (position >= options.maxHeaderBytes)
            {
                file.fail(IoErrorCode::ResourceLimit, "JPEG header exceeds maxHeaderBytes");
            }
            auto marker = file.read(position++, 1)[0];
            if (marker != 255)
            {
                file.fail(IoErrorCode::InvalidData, "Invalid JPEG marker");
            }
            do
            {
                if (position >= options.maxHeaderBytes)
                {
                    file.fail(IoErrorCode::ResourceLimit, "JPEG marker exceeds header budget");
                }
                marker = file.read(position++, 1)[0];
            } while (marker == 255);
            if (marker == 0xD9 || marker == 0xDA)
            {
                file.fail(IoErrorCode::InvalidData, "JPEG has no frame header");
            }
            if (marker == 0 || marker == 0xD8 || (marker >= 0xD0 && marker <= 0xD7))
            {
                file.fail(IoErrorCode::InvalidData, "Unexpected standalone JPEG marker");
            }
            const auto length_bytes = file.read(position, 2);
            const auto length = integer(length_bytes, false);
            if (length < 2)
            {
                file.fail(IoErrorCode::InvalidData, "Invalid JPEG segment length");
            }
            if (addOffset(position, length) > options.maxHeaderBytes)
            {
                file.fail(IoErrorCode::ResourceLimit, "JPEG header exceeds maxHeaderBytes");
            }
            file.require(position, length);
            if (marker == 0xC0 || marker == 0xC1 || marker == 0xC2)
            {
                if (length < 8)
                {
                    file.fail(IoErrorCode::InvalidData, "Invalid JPEG frame");
                }
                const auto frame = file.read(position + 2, 6);
                if (frame[0] != 8 || (frame[5] != 1 && frame[5] != 3))
                {
                    file.fail(IoErrorCode::UnsupportedFormat,
                              "JPEG supports 8-bit grayscale/RGB/YCbCr Huffman coding only");
                }
                if (length != 8U + 3U * frame[5])
                {
                    file.fail(IoErrorCode::InvalidData, "JPEG frame length disagrees with component count");
                }
                Raster result;
                result.kind = RasterKind::Jpeg;
                result.metadata.format = "JPEG";
                result.info = {static_cast<std::size_t>(integer(std::span(frame).subspan(3, 2), false)),
                               static_cast<std::size_t>(integer(std::span(frame).subspan(1, 2), false)),
                               frame[5] == 1 ? 1U : 3U,
                               PixelType::UInt8,
                               frame[5] == 1 ? ColorModel::Gray : ColorModel::RGB};
                result.info.validate();
                return result;
            }
            if ((marker >= 0xC3 && marker <= 0xCF) && marker != 0xC4 && marker != 0xC8 && marker != 0xCC)
            {
                file.fail(IoErrorCode::UnsupportedFormat, "Unsupported JPEG frame coding");
            }
            position = addOffset(position, length);
        }
    }

    void readCompressed(File& file, const Raster& raster, const ImageReadOptions& options, Image& image)
    {
        if (raster.info.byteCount() > options.maxDecodedBytes)
        {
            file.fail(IoErrorCode::ResourceLimit,
                      "PNG/JPEG full decode exceeds maxDecodedBytes; these codecs do not stream windows");
        }
        if (file.size() > options.maxInputBytes || file.size() > options.maxWorkingBytes ||
            file.size() > std::numeric_limits<std::size_t>::max())
        {
            file.fail(IoErrorCode::ResourceLimit, "Encoded image exceeds input/working budget");
        }
        const auto bytes = file.read(0, static_cast<std::size_t>(file.size()));
        codec::DecodeOptions codec_options{options.maxDecodedBytes, options.maxWorkingBytes - bytes.size()};
        if (raster.kind == RasterKind::Png)
        {
            codec::decodePng(bytes, codec_options, image);
        }
        else
        {
            codec::decodeJpeg(bytes, codec_options, image);
        }
    }
} // namespace placv::detail
