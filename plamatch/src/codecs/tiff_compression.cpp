#include <algorithm>
#include <array>

#include "tiff.h"

namespace plamatch::detail::tiff
{
    namespace
    {
        std::vector<std::uint8_t> lzw(std::span<const std::uint8_t> data, std::size_t expected)
        {
            std::array<unsigned, 4096> prefix{};
            std::array<std::uint8_t, 4096> suffix{}, stack{};
            std::size_t bit = 0;
            const auto read = [&](unsigned width)
            {
                unsigned value = 0;
                for (unsigned i = 0; i < width; ++i)
                {
                    if (bit / 8 >= data.size())
                    {
                        throw std::runtime_error("truncated TIFF LZW stream");
                    }
                    value = (value << 1) | ((data[bit / 8] >> (7 - bit % 8)) & 1U);
                    ++bit;
                }
                return value;
            };
            unsigned width = 9, next = 258;
            int previous = -1;
            std::vector<std::uint8_t> output;
            output.reserve(expected);
            if (read(width) != 256)
            {
                throw std::runtime_error("TIFF LZW clear code missing");
            }
            for (;;)
            {
                const auto code = read(width);
                if (code == 256)
                {
                    width = 9;
                    next = 258;
                    previous = -1;
                    continue;
                }
                if (code == 257)
                {
                    break;
                }
                if (code > next || (code == next && previous < 0))
                {
                    throw std::runtime_error("invalid TIFF LZW code");
                }
                unsigned current = code == next ? static_cast<unsigned>(previous) : code;
                std::size_t length = 0;
                while (current >= 258)
                {
                    if (current >= next || length >= stack.size())
                    {
                        throw std::runtime_error("invalid TIFF LZW dictionary chain");
                    }
                    stack[length++] = suffix[current];
                    current = prefix[current];
                }
                if (current > 255 || length >= stack.size())
                {
                    throw std::runtime_error("invalid TIFF LZW literal");
                }
                const auto first = static_cast<std::uint8_t>(current);
                stack[length++] = first;
                const auto extra = code == next ? 1U : 0U;
                if (length + extra > expected - output.size())
                {
                    throw std::runtime_error("TIFF LZW output exceeds strip/tile");
                }
                while (length)
                {
                    output.push_back(stack[--length]);
                }
                if (extra)
                {
                    output.push_back(first);
                }
                if (previous >= 0 && next < 4096)
                {
                    prefix[next] = static_cast<unsigned>(previous);
                    suffix[next++] = first;
                    // TIFF's early-change convention differs from GIF LZW.
                    if (width < 12 && next == (1U << width) - 1)
                    {
                        ++width;
                    }
                }
                previous = static_cast<int>(code);
            }
            if (output.size() != expected)
            {
                throw std::runtime_error("TIFF LZW output size mismatch");
            }
            return output;
        }

        std::vector<std::uint8_t> packBits(std::span<const std::uint8_t> data, std::size_t expected)
        {
            Bytes input(data);
            std::vector<std::uint8_t> output;
            output.reserve(expected);
            while (input.remaining())
            {
                const auto control = input.byte();
                if (control == 128)
                {
                    continue;
                }
                const auto count = control < 128 ? control + 1U : 257U - control;
                if (count > expected - output.size())
                {
                    throw std::runtime_error("TIFF PackBits run exceeds strip/tile");
                }
                if (control < 128)
                {
                    const auto values = input.take(count);
                    output.insert(output.end(), values.begin(), values.end());
                }
                else
                {
                    output.insert(output.end(), count, input.byte());
                }
            }
            if (output.size() != expected)
            {
                throw std::runtime_error("TIFF PackBits output size mismatch");
            }
            return output;
        }
    } // namespace

    std::vector<std::uint8_t>
    decompress(std::span<const std::uint8_t> bytes, unsigned compression, std::size_t expected)
    {
        if (compression == 1)
        {
            if (bytes.size() != expected)
            {
                throw std::runtime_error("uncompressed TIFF strip/tile size mismatch");
            }
            return {bytes.begin(), bytes.end()};
        }
        if (compression == 5)
        {
            return lzw(bytes, expected);
        }
        if (compression == 8 || compression == 32946)
        {
            return inflateZlib(bytes, expected);
        }
        if (compression == 32773)
        {
            return packBits(bytes, expected);
        }
        throw std::runtime_error("unsupported TIFF compression: " + std::to_string(compression));
    }

    void undoPredictor(std::vector<std::uint8_t>& bytes,
                       std::size_t width,
                       std::size_t height,
                       unsigned channels,
                       unsigned bits,
                       bool little)
    {
        const auto row_samples = width * channels;
        const auto stride = row_samples * (bits / 8);
        for (std::size_t y = 0; y < height; ++y)
        {
            for (std::size_t sample = channels; sample < row_samples; ++sample)
            {
                const auto position = y * stride + sample * (bits / 8);
                const auto previous = position - channels * (bits / 8);
                if (bits == 8)
                {
                    bytes[position] = static_cast<std::uint8_t>(bytes[position] + bytes[previous]);
                }
                else
                {
                    const auto lo = little ? 0U : 1U, hi = 1U - lo;
                    const unsigned value = (bytes[position + lo] | (unsigned(bytes[position + hi]) << 8)) +
                                           (bytes[previous + lo] | (unsigned(bytes[previous + hi]) << 8));
                    bytes[position + lo] = static_cast<std::uint8_t>(value);
                    bytes[position + hi] = static_cast<std::uint8_t>(value >> 8);
                }
            }
        }
    }
} // namespace plamatch::detail::tiff
