#include <algorithm>
#include <array>

#include "write_common.h"

namespace placv::detail
{
    namespace
    {
        std::uint32_t crcStep(std::uint32_t crc, std::span<const std::uint8_t> bytes)
        {
            static const std::array<std::uint32_t, 256> table = []() -> std::array<std::uint32_t, 256>
            {
                std::array<std::uint32_t, 256> result{};
                for (std::uint32_t i = 0; i < 256; ++i)
                {
                    std::uint32_t value = i;
                    for (unsigned bit = 0; bit < 8; ++bit)
                    {
                        value = (value >> 1) ^ ((value & 1) != 0 ? 0xedb88320U : 0U);
                    }
                    result[i] = value;
                }
                return result;
            }();
            for (const std::uint8_t value : bytes)
            {
                crc = table[(crc ^ value) & 255] ^ (crc >> 8);
            }
            return crc;
        }
        void append(std::vector<std::uint8_t>& bytes, std::uint64_t value, unsigned count, bool little = false)
        {
            for (unsigned i = 0; i < count; ++i)
            {
                bytes.push_back(static_cast<std::uint8_t>(value >> (8 * (little ? i : count - i - 1))));
            }
        }
        void chunk(WriteSink& sink, const std::array<std::uint8_t, 4>& kind, std::span<const std::uint8_t> data)
        {
            sink.integer(data.size(), 4);
            sink.write(kind);
            sink.write(data);
            sink.integer(crcStep(crcStep(UINT32_MAX, kind), data) ^ UINT32_MAX, 4);
        }
    } // namespace

    void writePng(WriteSink& sink, ConstImageView image)
    {
        const std::array<std::uint8_t, 8> signature{137, 80, 78, 71, 13, 10, 26, 10};
        sink.write(signature);
        const bool wide = image.pixelType() == PixelType::UInt16;
        const std::array<std::uint8_t, 4> color_types{0, 4, 2, 6};
        std::vector<std::uint8_t> header;
        append(header, image.width(), 4);
        append(header, image.height(), 4);
        header.push_back(wide ? 16 : 8);
        header.push_back(color_types[image.bands() - 1]);
        header.insert(header.end(), {0, 0, 0});
        chunk(sink, {'I', 'H', 'D', 'R'}, header);
        if (image.info().rowBytes() == SIZE_MAX)
        {
            throw ResourceError("PNG scanline size overflows");
        }
        std::vector<std::uint8_t> row(image.info().rowBytes() + 1);
        std::vector<std::uint8_t> block;
        block.reserve(65546);
        std::uint32_t adler_a = 1, adler_b = 0;
        bool first = true;
        for (std::size_t y = 0; y < image.height(); ++y)
        {
            row[0] = 0; // No PNG filtering: deterministic streaming output.
            if (wide)
            {
                const std::span<const std::uint16_t> input = image.row<std::uint16_t>(y);
                for (std::size_t i = 0; i < input.size(); ++i)
                {
                    row[1 + 2 * i] = static_cast<std::uint8_t>(input[i] >> 8);
                    row[2 + 2 * i] = static_cast<std::uint8_t>(input[i]);
                }
            }
            else
            {
                const std::span<const std::uint8_t> input = image.row<std::uint8_t>(y);
                std::copy(input.begin(), input.end(), row.begin() + 1);
            }
            for (const std::uint8_t value : row)
            {
                adler_a = (adler_a + value) % 65521;
                adler_b = (adler_b + adler_a) % 65521;
            }
            std::size_t offset = 0;
            while (offset < row.size())
            {
                const std::size_t count = std::min<std::size_t>(65535, row.size() - offset);
                const bool last = y == image.height() - 1 && count == row.size() - offset;
                block.clear();
                if (first)
                {
                    block.insert(block.end(), {0x78, 0x01});
                    first = false;
                }
                block.push_back(last ? 1 : 0); // Byte-aligned stored DEFLATE block.
                append(block, count, 2, true);
                append(block, count ^ 65535, 2, true);
                block.insert(block.end(), row.begin() + offset, row.begin() + offset + count);
                if (last)
                {
                    append(block, (adler_b << 16) | adler_a, 4);
                }
                chunk(sink, {'I', 'D', 'A', 'T'}, block);
                offset += count;
            }
        }
        chunk(sink, {'I', 'E', 'N', 'D'}, {});
    }
} // namespace placv::detail
