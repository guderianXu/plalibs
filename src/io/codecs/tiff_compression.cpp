// Adapted from the local PlaMatch standalone codec; see docs/CODEC_SOURCES.md.
#include <algorithm>
#include <array>

#include "tiff.h"

namespace placv::detail::codec::tiff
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
                        throw ComputationError("truncated TIFF LZW stream");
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
                throw ComputationError("TIFF LZW clear code missing");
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
                    throw ComputationError("invalid TIFF LZW code");
                }
                unsigned current = code == next ? static_cast<unsigned>(previous) : code;
                std::size_t length = 0;
                while (current >= 258)
                {
                    if (current >= next || length >= stack.size())
                    {
                        throw ComputationError("invalid TIFF LZW dictionary chain");
                    }
                    stack[length++] = suffix[current];
                    current = prefix[current];
                }
                if (current > 255 || length >= stack.size())
                {
                    throw ComputationError("invalid TIFF LZW literal");
                }
                const auto first = static_cast<std::uint8_t>(current);
                stack[length++] = first;
                const auto extra = code == next ? 1U : 0U;
                if (length + extra > expected - output.size())
                {
                    throw ComputationError("TIFF LZW output exceeds strip/tile");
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
                throw ComputationError("TIFF LZW output size mismatch");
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
                    throw ComputationError("TIFF PackBits run exceeds strip/tile");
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
                throw ComputationError("TIFF PackBits output size mismatch");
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
                throw ComputationError("uncompressed TIFF strip/tile size mismatch");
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
        throw ComputationError("unsupported TIFF compression: " + std::to_string(compression));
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
                const auto size = bits / 8;
                std::uint64_t value = 0, prior = 0;
                for (unsigned b = 0; b < size; ++b)
                {
                    const auto index = little ? b : size - b - 1;
                    value |= std::uint64_t(bytes[position + index]) << (8 * b);
                    prior |= std::uint64_t(bytes[previous + index]) << (8 * b);
                }
                value += prior;
                for (unsigned b = 0; b < size; ++b)
                {
                    bytes[position + (little ? b : size - b - 1)] = static_cast<std::uint8_t>(value >> (8 * b));
                }
            }
        }
    }
} // namespace placv::detail::codec::tiff
