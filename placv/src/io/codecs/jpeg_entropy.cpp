// Adapted from the local PlaMatch standalone codec; see docs/CODEC_SOURCES.md.
#include <algorithm>
#include <cmath>

#include "jpeg.h"

namespace placv::detail::codec::jpeg
{
    unsigned Entropy::read(unsigned count)
    {
        unsigned result = 0;
        for (unsigned i = 0; i < count; ++i)
        {
            if (_remaining == 0)
            {
                _byte = _bytes.byte();
                if (_byte == 255 && _bytes.byte() != 0)
                {
                    throw ComputationError("unexpected JPEG entropy marker");
                }
                _remaining = 8;
            }
            result = (result << 1) | ((_byte >> --_remaining) & 1U);
        }
        return result;
    }

    unsigned Entropy::symbol(const Huffman& table)
    {
        if (!table.ready)
        {
            throw ComputationError("missing JPEG Huffman table");
        }
        unsigned code = 0, first = 0, offset = 0;
        for (unsigned length = 1; length <= 16; ++length)
        {
            code = (code << 1) | read(1);
            if (code >= first && code - first < table.counts[length])
            {
                return table.values[offset + code - first];
            }
            offset += table.counts[length];
            first = (first + table.counts[length]) << 1;
        }
        throw ComputationError("invalid JPEG Huffman symbol");
    }

    int Entropy::extend(unsigned count)
    {
        if (count > 16)
        {
            throw ComputationError("invalid JPEG amplitude size");
        }
        if (count == 0)
        {
            return 0;
        }
        const auto value = read(count);
        return value < (1U << (count - 1)) ? static_cast<int>(value) - static_cast<int>((1U << count) - 1)
                                           : static_cast<int>(value);
    }

    void Decoder::block(Entropy& bits,
                        Component& component,
                        std::array<int, 64>& coefficients,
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
                const auto size = bits.symbol(_dc[component.dc]);
                if (size > 11)
                {
                    throw ComputationError("invalid JPEG DC category");
                }
                component.predictor += bits.extend(size);
                if (std::abs(component.predictor) > 1 << 20)
                {
                    throw ComputationError("JPEG DC predictor overflow");
                }
                const auto coefficient = std::int64_t(component.predictor) * step;
                if (std::abs(coefficient) > (1 << 24))
                {
                    throw ComputationError("JPEG DC coefficient overflow");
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
                const auto symbol = bits.symbol(_ac[component.ac]);
                unsigned run = symbol >> 4, size = symbol & 15;
                if (size == 0)
                {
                    if (run == 15)
                    {
                        k += 16;
                        if (k > end + 1)
                        {
                            throw ComputationError("JPEG zero run exceeds band");
                        }
                        continue;
                    }
                    if (!_progressive && run != 0)
                    {
                        throw ComputationError("invalid sequential JPEG EOB");
                    }
                    eob_run = _progressive ? (1U << run) + bits.read(run) - 1 : 0;
                    return;
                }
                if (size > 10 || run > end - k)
                {
                    throw ComputationError("invalid JPEG AC amplitude/run");
                }
                k += run;
                coefficients[zigzag[k++]] = bits.extend(size) * step;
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
                const auto symbol = bits.symbol(_ac[component.ac]);
                unsigned run = symbol >> 4, size = symbol & 15;
                int value = 0;
                if (size)
                {
                    if (size != 1)
                    {
                        throw ComputationError("invalid JPEG AC refinement size");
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
                    throw ComputationError("JPEG AC refinement run exceeds band");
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

    void Decoder::scan(std::span<const std::uint8_t> payload)
    {
        if (!_frameReady)
        {
            throw ComputationError("JPEG scan precedes frame");
        }
        Bytes bytes(payload);
        const auto count = bytes.byte();
        if (count == 0 || count > _components.size())
        {
            throw ComputationError("invalid JPEG scan component count");
        }
        std::vector<std::size_t> selected;
        unsigned blocks_per_mcu = 0;
        for (unsigned i = 0; i < count; ++i)
        {
            const auto id = bytes.byte(), tables = bytes.byte();
            const auto found =
                std::find_if(_components.begin(), _components.end(), [id](const Component& c) { return c.id == id; });
            if (found == _components.end() ||
                std::find(selected.begin(), selected.end(), static_cast<std::size_t>(found - _components.begin())) !=
                    selected.end())
            {
                throw ComputationError("unknown or duplicate JPEG scan component");
            }
            found->dc = tables >> 4;
            found->ac = tables & 15;
            found->predictor = 0;
            if (found->dc > 3 || found->ac > 3 || !_quantReady[found->quant])
            {
                throw ComputationError("invalid/missing JPEG scan table");
            }
            if (found->quantCaptured && found->quantValues != _quant[found->quant])
            {
                throw ComputationError("JPEG quantizer changed within a component");
            }
            found->quantValues = _quant[found->quant];
            found->quantCaptured = true;
            selected.push_back(static_cast<std::size_t>(found - _components.begin()));
            blocks_per_mcu += found->h * found->v;
        }
        if (count > 1 && blocks_per_mcu > 10)
        {
            throw ComputationError("JPEG MCU has too many blocks");
        }
        const unsigned start = bytes.byte(), end = bytes.byte(), approximation = bytes.byte();
        const unsigned high = approximation >> 4, low = approximation & 15;
        if (bytes.remaining() || start > end || end > 63 || high > 13 || low > 13 ||
            (!_progressive && (start != 0 || end != 63 || high || low)) ||
            (_progressive && ((start == 0 && end != 0) || (start != 0 && count != 1) || (high && high != low + 1))))
        {
            throw ComputationError("invalid JPEG spectral selection/approximation");
        }
        for (const auto index : selected)
        {
            auto& component = _components[index];
            for (unsigned k = start; k <= end; ++k)
            {
                if ((high == 0 && component.progression[k] != -1) ||
                    (high && component.progression[k] != static_cast<int>(high)))
                {
                    throw ComputationError("invalid JPEG progressive scan order");
                }
                component.progression[k] = static_cast<int>(low);
            }
        }
        auto& first = _components[selected.front()];
        const auto cols = count == 1 ? first.actualCols : _mcuCols;
        const auto rows = count == 1 ? first.actualRows : _mcuRows;
        Entropy entropy(_stream);
        unsigned eob_run = 0, restart_number = 0;
        for (std::size_t mcu = 0; mcu < rows * cols; ++mcu)
        {
            if (_restart && mcu && mcu % _restart == 0)
            {
                if (eob_run)
                {
                    throw ComputationError("JPEG EOB run crosses restart");
                }
                entropy.align();
                if (_stream.byte() != 255)
                {
                    throw ComputationError("JPEG restart marker missing");
                }
                unsigned marker;
                do
                {
                    marker = _stream.byte();
                } while (marker == 255);
                if (marker != 208 + (restart_number++ % 8))
                {
                    throw ComputationError("JPEG restart sequence mismatch");
                }
                for (auto& component : _components)
                {
                    component.predictor = 0;
                }
            }
            for (const auto index : selected)
            {
                auto& component = _components[index];
                const auto vertical = count == 1 ? 1U : component.v;
                const auto horizontal = count == 1 ? 1U : component.h;
                for (unsigned y = 0; y < vertical; ++y)
                {
                    for (unsigned x = 0; x < horizontal; ++x)
                    {
                        const auto row = (mcu / cols) * vertical + y, col = (mcu % cols) * horizontal + x;
                        block(entropy,
                              component,
                              component.coefficients[row * component.cols + col],
                              start,
                              end,
                              high,
                              low,
                              eob_run);
                    }
                }
            }
        }
        if (eob_run)
        {
            throw ComputationError("JPEG EOB run exceeds scan");
        }
        entropy.align();
    }
} // namespace placv::detail::codec::jpeg
