#include <algorithm>
#include <bit>
#include <limits>

#include "decoder.h"

namespace plamatch::detail
{
    namespace
    {
        class Little
        {
        public:
            explicit Little(std::span<const std::uint8_t> bytes) : _bytes(bytes)
            {
            }
            unsigned u16(std::size_t offset) const
            {
                const auto value = take(offset, 2);
                return value[0] | (unsigned(value[1]) << 8);
            }
            std::uint32_t u32(std::size_t offset) const
            {
                const auto value = take(offset, 4);
                return value[0] | (std::uint32_t(value[1]) << 8) | (std::uint32_t(value[2]) << 16) |
                       (std::uint32_t(value[3]) << 24);
            }
            std::span<const std::uint8_t> take(std::size_t offset, std::size_t count) const
            {
                if (offset > _bytes.size() || count > _bytes.size() - offset)
                {
                    throw std::runtime_error("truncated BMP");
                }
                return _bytes.subspan(offset, count);
            }

        private:
            std::span<const std::uint8_t> _bytes;
        };

        using Palette = std::vector<std::array<std::uint8_t, 3>>;

        void palettePixel(Image& output, std::size_t x, std::size_t y, unsigned index, const Palette& palette)
        {
            if (x >= output.width || y >= output.height || index >= palette.size())
            {
                throw std::runtime_error("BMP run/palette index out of bounds");
            }
            const auto target = 3 * (y * output.width + x);
            std::copy(palette[index].begin(), palette[index].end(), output.rgb.begin() + target);
        }

        void rle(Image& output, std::span<const std::uint8_t> data, const Palette& palette, unsigned bits)
        {
            for (std::size_t y = 0; y < output.height; ++y)
            {
                for (std::size_t x = 0; x < output.width; ++x)
                {
                    palettePixel(output, x, y, 0, palette);
                }
            }
            Bytes input(data);
            std::size_t x = 0, y = 0;
            while (input.remaining())
            {
                const auto count = input.byte(), value = input.byte();
                if (count)
                {
                    for (unsigned i = 0; i < count; ++i)
                    {
                        if (y >= output.height)
                        {
                            throw std::runtime_error("BMP RLE row out of bounds");
                        }
                        const auto index = bits == 8 ? value : (value >> (i % 2 == 0 ? 4 : 0)) & 15U;
                        palettePixel(output, x++, output.height - y - 1, index, palette);
                    }
                }
                else if (value == 0)
                {
                    x = 0;
                    ++y;
                }
                else if (value == 1)
                {
                    return;
                }
                else if (value == 2)
                {
                    x += input.byte();
                    y += input.byte();
                    if (x > output.width || y >= output.height)
                    {
                        throw std::runtime_error("BMP RLE delta out of bounds");
                    }
                }
                else
                {
                    const auto count_bytes = bits == 8 ? value : (value + 1U) / 2;
                    const auto run = input.take(count_bytes);
                    for (unsigned i = 0; i < value; ++i)
                    {
                        if (y >= output.height)
                        {
                            throw std::runtime_error("BMP RLE absolute row out of bounds");
                        }
                        const auto index = bits == 8 ? run[i] : (run[i / 2] >> (i % 2 == 0 ? 4 : 0)) & 15U;
                        palettePixel(output, x++, output.height - y - 1, index, palette);
                    }
                    if (count_bytes % 2)
                    {
                        input.byte();
                    }
                }
            }
            throw std::runtime_error("BMP RLE end marker missing");
        }

        std::uint8_t component(std::uint32_t value, std::uint32_t mask)
        {
            const auto shift = std::countr_zero(mask);
            const auto maximum = mask >> shift;
            return static_cast<std::uint8_t>((std::uint64_t((value & mask) >> shift) * 255 + maximum / 2) / maximum);
        }
    } // namespace

    Image decodeBmp(std::span<const std::uint8_t> bytes, const DecodeOptions& options)
    {
        const Little input(bytes);
        if (input.u16(0) != 0x4D42)
        {
            throw std::runtime_error("invalid BMP signature");
        }
        const auto file_size = input.u32(2), pixel_offset = input.u32(10), dib = input.u32(14);
        if (dib != 12 && dib != 40 && dib != 52 && dib != 56 && dib != 108 && dib != 124)
        {
            throw std::runtime_error("unsupported BMP DIB header");
        }
        input.take(14, dib);
        const auto width_field = dib == 12 ? input.u16(18) : input.u32(18);
        const auto height_field = dib == 12 ? input.u16(20) : input.u32(22);
        // Modern DIB heights encode a top-down raster using signed two's-complement;
        // decode the sign and magnitude directly, including the INT32_MIN boundary.
        const bool top_down = dib != 12 && (height_field & 0x80000000U) != 0;
        if (width_field == 0 || width_field > 0x7FFFFFFFU || height_field == 0)
        {
            throw std::runtime_error("invalid BMP dimensions");
        }
        const auto width = static_cast<std::size_t>(width_field);
        const auto height = static_cast<std::size_t>(top_down ? 0x100000000ULL - height_field : height_field);
        checkImageSize(width, height, options);
        const auto planes = input.u16(dib == 12 ? 22 : 26), bits = input.u16(dib == 12 ? 24 : 28);
        const auto compression = dib == 12 ? 0 : input.u32(30);
        if (planes != 1 || (bits != 1 && bits != 4 && bits != 8 && bits != 16 && bits != 24 && bits != 32))
        {
            throw std::runtime_error("unsupported BMP bit depth or plane count");
        }
        if (compression > 3 || (compression == 1 && bits != 8) || (compression == 2 && bits != 4) ||
            (compression == 3 && bits != 16 && bits != 32) || ((compression == 1 || compression == 2) && top_down))
        {
            throw std::runtime_error("unsupported BMP compression/bit depth combination");
        }
        std::size_t header_end = 14 + dib;
        std::array<std::uint32_t, 3> masks = bits == 16 ? std::array<std::uint32_t, 3>{0x7C00, 0x03E0, 0x001F}
                                                        : std::array<std::uint32_t, 3>{0xFF0000, 0xFF00, 0xFF};
        if (compression == 3)
        {
            const std::size_t mask_offset = dib >= 52 ? 54 : header_end;
            for (std::size_t c = 0; c < 3; ++c)
            {
                masks[c] = input.u32(mask_offset + c * 4);
            }
            if (dib == 40)
            {
                header_end += 12;
            }
            for (const auto mask : masks)
            {
                if (mask == 0 || std::uint64_t(mask) >= (std::uint64_t{1} << bits))
                {
                    throw std::runtime_error("invalid BMP bitfield mask");
                }
                const auto run = mask >> std::countr_zero(mask);
                if ((run & (run + 1U)) != 0)
                {
                    throw std::runtime_error("non-contiguous BMP bitfield mask");
                }
            }
            if ((masks[0] & masks[1]) || (masks[1] & masks[2]) || (masks[0] & masks[2]))
            {
                throw std::runtime_error("overlapping BMP bitfield masks");
            }
        }
        Palette palette;
        if (bits <= 8)
        {
            const auto used = dib == 12 ? 0 : input.u32(46);
            const auto count = used == 0 ? 1U << bits : used;
            if (count > (1U << bits))
            {
                throw std::runtime_error("BMP palette exceeds bit depth");
            }
            const std::size_t entry_size = dib == 12 ? 3 : 4;
            for (unsigned i = 0; i < count; ++i)
            {
                const auto entry = input.take(header_end + i * entry_size, entry_size);
                palette.push_back({entry[2], entry[1], entry[0]});
            }
            header_end += count * entry_size;
        }
        if (pixel_offset < header_end || pixel_offset > bytes.size() ||
            (file_size != 0 && (file_size > bytes.size() || file_size < pixel_offset)))
        {
            throw std::runtime_error("invalid BMP file/pixel offset");
        }
        Image output{width, height, std::vector<std::uint8_t>(width * height * 3)};
        const auto data = bytes.subspan(pixel_offset, (file_size == 0 ? bytes.size() : file_size) - pixel_offset);
        if (compression == 1 || compression == 2)
        {
            rle(output, data, palette, bits);
            return output;
        }
        const auto stride = ((checkedProduct(width, bits) + 31) / 32) * 4;
        if (checkedProduct(stride, height) > data.size())
        {
            throw std::runtime_error("truncated BMP raster");
        }
        for (std::size_t y = 0; y < height; ++y)
        {
            const auto row = data.subspan((top_down ? y : height - y - 1) * stride, stride);
            for (std::size_t x = 0; x < width; ++x)
            {
                if (bits <= 8)
                {
                    const auto index = (row[(x * bits) / 8] >> (8 - bits - (x * bits) % 8)) & ((1U << bits) - 1);
                    palettePixel(output, x, y, index, palette);
                }
                else if (bits == 24)
                {
                    for (std::size_t c = 0; c < 3; ++c)
                    {
                        output.rgb[3 * (y * width + x) + c] = row[3 * x + 2 - c];
                    }
                }
                else
                {
                    std::uint32_t value = 0;
                    for (unsigned b = 0; b < bits / 8; ++b)
                    {
                        value |= std::uint32_t(row[x * (bits / 8) + b]) << (8 * b);
                    }
                    for (std::size_t c = 0; c < 3; ++c)
                    {
                        output.rgb[3 * (y * width + x) + c] = component(value, masks[c]);
                    }
                }
            }
        }
        return output;
    }
} // namespace plamatch::detail
