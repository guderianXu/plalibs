#include <algorithm>
#include <cmath>

#include "jpeg.h"

namespace plamatch::detail::jpeg
{
    namespace
    {
        int signedAmplitude(unsigned value, unsigned count)
        {
            return value < (1U << (count - 1)) ? static_cast<int>(value) - static_cast<int>((1U << count) - 1)
                                               : static_cast<int>(value);
        }
    } // namespace

    void Huffman::prepare()
    {
        // DHT may redefine a table between progressive scans, including shorter tables.
        prefix.fill({});
        unsigned index = 0, first = 0;
        for (unsigned length = 1; length <= prefixBits; ++length)
        {
            const unsigned extra = prefixBits - length;
            for (unsigned i = 0; i < counts[length]; ++i, ++first)
            {
                const auto value = values[index++];
                const unsigned size = value & 15;
                for (unsigned j = 0; j < (1U << extra); ++j)
                {
                    // A nonempty JPEG amplitude can never be zero. Cache it only if
                    // the entire magnitude is available after this code in the prefix.
                    const int amplitude = size && size <= extra ? signedAmplitude(j >> (extra - size), size) : 0;
                    prefix[(first << extra) + j] =
                        {value, static_cast<std::uint8_t>(length), static_cast<std::int16_t>(amplitude)};
                }
            }
            first <<= 1;
        }
        ready = true;
    }

    void Entropy::fill(unsigned count)
    {
        // Look ahead only through entropy bytes. Leave RST, EOI and the next scan
        // marker to the segment parser, even when fewer than prefixBits remain.
        while (_remaining < count)
        {
            const auto p = _bytes.rest();
            if (p.size() >= 4 && p[0] != 255 && p[1] != 255 && p[2] != 255 && p[3] != 255)
            {
                const auto word = (std::uint32_t(p[0]) << 24) | (std::uint32_t(p[1]) << 16) |
                                  (std::uint32_t(p[2]) << 8) | p[3];
                _buffer = (_buffer << 32) | word;
                _remaining += 32;
                _bytes.take(4);
                return;
            }
            if (p.empty() || (p[0] == 255 && (p.size() == 1 || p[1] != 0))) return;
            _buffer = (_buffer << 8) | p[0];
            _remaining += 8;
            _bytes.take(p[0] == 255 ? 2 : 1);
        }
    }

    void Entropy::align()
    {
        if (_remaining >= 8)
        {
            throw std::runtime_error("excess JPEG entropy bytes");
        }
        _remaining = 0;
    }

#if defined(_MSC_VER)
    __forceinline
#endif
    unsigned Entropy::read(unsigned count)
    {
        if (_remaining < count)
        {
            fill(count);
            if (_remaining < count) throw std::runtime_error("unexpected end of JPEG entropy data");
        }
        _remaining -= count;
        return static_cast<unsigned>(_buffer >> _remaining) & ((1U << count) - 1);
    }

#if defined(_MSC_VER)
    __forceinline
#endif
    Huffman::Code Entropy::code(const Huffman& table)
    {
        constexpr unsigned width = Huffman::prefixBits;
        if (_remaining < width) fill(width);
        if (_remaining >= width)
        {
            const auto result = table.prefix[(_buffer >> (_remaining - width)) & ((1U << width) - 1)];
            if (result.length)
            {
                _remaining -= result.length;
                return result;
            }
        }
        return longCode(table);
    }

    Huffman::Code Entropy::longCode(const Huffman& table)
    {
        if (!table.ready) throw std::runtime_error("missing JPEG Huffman table");
        unsigned bits = 0, first = 0, offset = 0;
        for (unsigned length = 1; length <= 16; ++length)
        {
            bits = (bits << 1) | read(1);
            if (bits >= first && bits - first < table.counts[length])
            {
                return {table.values[offset + bits - first], static_cast<std::uint8_t>(length), 0};
            }
            offset += table.counts[length];
            first = (first + table.counts[length]) << 1;
        }
        throw std::runtime_error("invalid JPEG Huffman symbol");
    }

    int Entropy::extend(unsigned count)
    {
        return count ? signedAmplitude(read(count), count) : 0;
    }

    void Decoder::block(Entropy& bits,
                        Component& component,
                        Block& coefficients,
                        unsigned start,
                        unsigned end,
                        unsigned high,
                        unsigned low,
                        unsigned& eob_run)
    {
        const int step = 1 << low;
        if (start == 0)
        {
            if (high == 0)
            {
                const auto size = bits.code(_dc[component.dc]).value;
                if (size > 11)
                {
                    throw std::runtime_error("invalid JPEG DC category");
                }
                component.predictor += bits.extend(size);
                if (std::abs(component.predictor) > 1 << 20)
                {
                    throw std::runtime_error("JPEG DC predictor overflow");
                }
                const auto coefficient = std::int64_t(component.predictor) * step;
                if (std::abs(coefficient) > (1 << 24))
                {
                    throw std::runtime_error("JPEG DC coefficient overflow");
                }
                coefficients[0] = static_cast<int>(coefficient);
            }
            else
            {
                coefficients[0] += static_cast<int>(bits.read(1)) * step;
            }
            if (_progressive)
            {
                return;
            }
            start = 1;
        }
        unsigned k = start;
        if (high == 0)
        {
            if (eob_run)
            {
                --eob_run;
                return;
            }
            while (k <= end)
            {
                const auto token = bits.code(_ac[component.ac]);
                const auto symbol = token.value;
                unsigned run = symbol >> 4, size = symbol & 15;
                if (size == 0)
                {
                    if (run == 15)
                    {
                        k += 16;
                        if (k > end + 1)
                        {
                            throw std::runtime_error("JPEG zero run exceeds band");
                        }
                        continue;
                    }
                    if (!_progressive && run != 0)
                    {
                        throw std::runtime_error("invalid sequential JPEG EOB");
                    }
                    eob_run = _progressive ? (1U << run) + bits.read(run) - 1 : 0;
                    return;
                }
                if (size > 10 || run > end - k)
                {
                    throw std::runtime_error("invalid JPEG AC amplitude/run");
                }
                k += run;
                coefficients[zigzag[k++]] = bits.amplitude(token) * step;
            }
            return;
        }
        const auto refine = [&](int& coefficient)
        {
            if (bits.read(1) && (std::abs(coefficient) & step) == 0)
            {
                coefficient += coefficient > 0 ? step : -step;
            }
        };
        if (eob_run == 0)
        {
            while (k <= end)
            {
                const auto symbol = bits.code(_ac[component.ac]).value;
                unsigned run = symbol >> 4, size = symbol & 15;
                int value = 0;
                if (size)
                {
                    if (size != 1)
                    {
                        throw std::runtime_error("invalid JPEG AC refinement size");
                    }
                    value = bits.read(1) ? step : -step;
                }
                else if (run != 15)
                {
                    eob_run = (1U << run) + bits.read(run);
                    break;
                }
                while (k <= end)
                {
                    auto& coefficient = coefficients[zigzag[k]];
                    if (coefficient != 0)
                    {
                        refine(coefficient);
                    }
                    else if (run == 0)
                    {
                        break;
                    }
                    else
                    {
                        --run;
                    }
                    ++k;
                }
                if (k > end)
                {
                    throw std::runtime_error("JPEG AC refinement run exceeds band");
                }
                if (value)
                {
                    coefficients[zigzag[k]] = value;
                }
                ++k;
            }
        }
        if (eob_run)
        {
            for (; k <= end; ++k)
            {
                auto& coefficient = coefficients[zigzag[k]];
                if (coefficient != 0)
                {
                    refine(coefficient);
                }
            }
            --eob_run;
        }
    }
} // namespace plamatch::detail::jpeg
