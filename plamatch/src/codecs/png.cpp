#include <algorithm>
#include <cmath>
#include <string>

#include "decoder.h"

namespace plamatch::detail
{
    namespace
    {
        std::uint32_t crc32(std::span<const std::uint8_t> data)
        {
            std::uint32_t crc = 0xFFFFFFFFU;
            for (const auto value : data)
            {
                crc ^= value;
                for (int bit = 0; bit < 8; ++bit)
                {
                    crc = (crc >> 1) ^ (0xEDB88320U & (0U - (crc & 1U)));
                }
            }
            return ~crc;
        }

        struct Header
        {
            std::size_t width = 0, height = 0;
            unsigned depth = 0, type = 0, channels = 0, interlace = 0;
        };
        struct Pass
        {
            std::size_t x, y, dx, dy;
        };
        constexpr Pass adam7[]{
            {0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4}, {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}};

        std::size_t passSize(std::size_t size, std::size_t start, std::size_t step)
        {
            return size <= start ? 0 : (size - start + step - 1) / step;
        }

        Header header(std::span<const std::uint8_t> payload, const DecodeOptions& options)
        {
            if (payload.size() != 13)
            {
                throw std::runtime_error("invalid PNG IHDR length");
            }
            Bytes data(payload);
            Header h;
            h.width = data.be32();
            h.height = data.be32();
            h.depth = data.byte();
            h.type = data.byte();
            if (data.byte() != 0 || data.byte() != 0)
            {
                throw std::runtime_error("unsupported PNG compression/filter method");
            }
            h.interlace = data.byte();
            checkImageSize(h.width, h.height, options);
            if (h.interlace > 1)
            {
                throw std::runtime_error("invalid PNG interlace method");
            }
            switch (h.type)
            {
            case 0:
                h.channels = 1;
                break;
            case 2:
                h.channels = 3;
                break;
            case 3:
                h.channels = 1;
                break;
            case 4:
                h.channels = 2;
                break;
            case 6:
                h.channels = 4;
                break;
            default:
                throw std::runtime_error("invalid PNG colour type");
            }
            const bool valid = h.depth == 8 || (h.depth == 16 && h.type != 3) ||
                               ((h.depth == 1 || h.depth == 2 || h.depth == 4) && (h.type == 0 || h.type == 3));
            if (!valid)
            {
                throw std::runtime_error("invalid PNG bit depth for colour type");
            }
            return h;
        }

        int paeth(int a, int b, int c)
        {
            const int p = a + b - c;
            const int da = std::abs(p - a), db = std::abs(p - b), dc = std::abs(p - c);
            return da <= db && da <= dc ? a : db <= dc ? b : c;
        }

        void reconstruct(std::span<const std::uint8_t> raw,
                         const Header& h,
                         const Pass& pass,
                         std::span<const std::uint8_t> palette,
                         Image& output,
                         std::size_t& offset)
        {
            const auto width = passSize(h.width, pass.x, pass.dx), height = passSize(h.height, pass.y, pass.dy);
            if (width == 0 || height == 0)
            {
                return;
            }
            const auto row_bytes = (width * h.channels * h.depth + 7) / 8;
            const auto bpp = std::max<std::size_t>(1, (h.channels * h.depth + 7) / 8);
            std::vector<std::uint8_t> previous(row_bytes), row(row_bytes);
            for (std::size_t y = 0; y < height; ++y)
            {
                const auto filter = raw[offset++];
                if (filter > 4)
                {
                    throw std::runtime_error("invalid PNG row filter");
                }
                for (std::size_t i = 0; i < row_bytes; ++i)
                {
                    const int left = i < bpp ? 0 : row[i - bpp];
                    const int up = previous[i], corner = i < bpp ? 0 : previous[i - bpp];
                    const int predictor = filter == 0   ? 0
                                          : filter == 1 ? left
                                          : filter == 2 ? up
                                          : filter == 3 ? (left + up) / 2
                                                        : paeth(left, up, corner);
                    row[i] = static_cast<std::uint8_t>(raw[offset++] + predictor);
                }
                const auto sample = [&](std::size_t index) -> unsigned
                {
                    if (h.depth == 16)
                    {
                        return (unsigned(row[index * 2]) << 8) | row[index * 2 + 1];
                    }
                    if (h.depth == 8)
                    {
                        return row[index];
                    }
                    const auto bit = index * h.depth;
                    return (row[bit / 8] >> (8 - h.depth - bit % 8)) & ((1U << h.depth) - 1);
                };
                for (std::size_t x = 0; x < width; ++x)
                {
                    const auto target = ((pass.y + y * pass.dy) * h.width + pass.x + x * pass.dx) * 3;
                    const unsigned max_sample = (1U << h.depth) - 1;
                    for (unsigned c = 0; c < 3; ++c)
                    {
                        const auto value = sample(x * h.channels + ((h.type == 2 || h.type == 6) ? c : 0));
                        if (h.type == 3)
                        {
                            if (value >= palette.size() / 3)
                            {
                                throw std::runtime_error("PNG palette index out of range");
                            }
                            output.rgb[target + c] = palette[3 * value + c];
                        }
                        else
                        {
                            output.rgb[target + c] =
                                static_cast<std::uint8_t>((value * 255U + max_sample / 2) / max_sample);
                        }
                    }
                }
                row.swap(previous);
            }
        }
    } // namespace

    Image decodePng(std::span<const std::uint8_t> bytes, const DecodeOptions& options)
    {
        constexpr std::array<std::uint8_t, 8> signature{137, 80, 78, 71, 13, 10, 26, 10};
        if (bytes.size() < 8 || !std::equal(signature.begin(), signature.end(), bytes.begin()))
        {
            throw std::runtime_error("invalid PNG signature");
        }
        Bytes stream(bytes.subspan(8));
        Header h;
        bool have_header = false, have_data = false, data_ended = false, ended = false;
        std::vector<std::uint8_t> compressed, palette;
        while (stream.remaining() != 0 && !ended)
        {
            const auto length = stream.be32();
            const auto chunk = stream.take(checkedProduct(1, std::size_t(length) + 4));
            if (crc32(chunk) != stream.be32())
            {
                throw std::runtime_error("PNG chunk CRC mismatch");
            }
            const std::string type(reinterpret_cast<const char*>(chunk.data()), 4);
            const auto payload = chunk.subspan(4);
            for (const auto value : chunk.first(4))
            {
                if (!((value >= 'A' && value <= 'Z') || (value >= 'a' && value <= 'z')))
                {
                    throw std::runtime_error("invalid PNG chunk name");
                }
            }
            if ((chunk[2] & 32) != 0 || (!have_header && type != "IHDR"))
            {
                throw std::runtime_error("invalid PNG chunk order or reserved bit");
            }
            if (have_data && type != "IDAT")
            {
                data_ended = true;
            }
            if (type == "IHDR")
            {
                if (have_header)
                {
                    throw std::runtime_error("duplicate PNG IHDR");
                }
                h = header(payload, options);
                have_header = true;
            }
            else if (type == "PLTE")
            {
                if (have_data || !palette.empty() || length == 0 || length > 768 || length % 3 != 0 || h.type == 0 ||
                    h.type == 4)
                {
                    throw std::runtime_error("invalid PNG palette");
                }
                palette.assign(payload.begin(), payload.end());
            }
            else if (type == "IDAT")
            {
                if (data_ended || (h.type == 3 && palette.empty()))
                {
                    throw std::runtime_error("invalid PNG IDAT order");
                }
                if (payload.size() > options.maxWorkingBytes - std::min(options.maxWorkingBytes, compressed.size()))
                {
                    throw std::runtime_error("PNG compressed data exceeds working budget");
                }
                compressed.insert(compressed.end(), payload.begin(), payload.end());
                have_data = true;
            }
            else if (type == "IEND")
            {
                if (length != 0 || !have_data)
                {
                    throw std::runtime_error("invalid PNG IEND");
                }
                ended = true;
            }
            else if ((chunk[0] & 32) == 0)
            {
                throw std::runtime_error("unsupported critical PNG chunk: " + type);
            }
        }
        if (!ended || stream.remaining() != 0)
        {
            throw std::runtime_error("missing PNG IEND or trailing data");
        }
        if (h.type == 3 && palette.size() / 3 > (std::size_t{1} << h.depth))
        {
            throw std::runtime_error("PNG palette exceeds bit depth");
        }
        const std::array<Pass, 1> single{{{0, 0, 1, 1}}};
        const std::span<const Pass> passes = h.interlace ? std::span<const Pass>(adam7) : std::span<const Pass>(single);
        std::size_t expected = 0, max_row = 0;
        for (const auto& pass : passes)
        {
            const auto width = passSize(h.width, pass.x, pass.dx), height = passSize(h.height, pass.y, pass.dy);
            if (width == 0 || height == 0)
            {
                continue;
            }
            const auto row = (checkedProduct(checkedProduct(width, h.channels), h.depth) + 7) / 8;
            max_row = std::max(max_row, row);
            const auto size = checkedProduct(row + 1, height);
            if (size > options.maxWorkingBytes || expected > options.maxWorkingBytes - size)
            {
                throw std::runtime_error("PNG scanlines exceed working budget");
            }
            expected += size;
        }
        const auto rgb_size = checkedProduct(checkedProduct(h.width, h.height), 3);
        if (expected + rgb_size + compressed.size() + max_row * 2 > options.maxWorkingBytes)
        {
            throw std::runtime_error("PNG buffers exceed maxWorkingBytes");
        }
        const auto raw = inflateZlib(compressed, expected);
        Image output{h.width, h.height, std::vector<std::uint8_t>(rgb_size)};
        std::size_t offset = 0;
        for (const auto& pass : passes)
        {
            reconstruct(raw, h, pass, palette, output, offset);
        }
        return output;
    }
} // namespace plamatch::detail
