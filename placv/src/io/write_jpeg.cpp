#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

#include "write_common.h"

namespace placv::detail
{
    namespace
    {
        class EntropyWriter
        {
        public:
            explicit EntropyWriter(WriteSink& sink) : _sink(sink)
            {
            }
            void put(unsigned value, unsigned count)
            {
                for (unsigned i = count; i != 0; --i)
                {
                    _value = static_cast<std::uint8_t>((_value << 1) | ((value >> (i - 1)) & 1));
                    if (++_bits == 8)
                    {
                        _sink.integer(_value, 1);
                        if (_value == 255)
                        {
                            _sink.integer(0, 1);
                        }
                        _value = 0;
                        _bits = 0;
                    }
                }
            }
            void finish()
            {
                while (_bits != 0)
                {
                    put(1, 1);
                }
            }

        private:
            WriteSink& _sink;
            std::uint8_t _value = 0;
            unsigned _bits = 0;
        };

        std::array<int, 64> zigzag()
        {
            std::array<int, 64> result{};
            std::size_t next = 0;
            for (int sum = 0; sum <= 14; ++sum)
            {
                const int lo = std::max(0, sum - 7), hi = std::min(7, sum);
                if (sum % 2 == 0)
                {
                    for (int y = hi; y >= lo; --y)
                    {
                        result[next++] = 8 * y + sum - y;
                    }
                }
                else
                {
                    for (int y = lo; y <= hi; ++y)
                    {
                        result[next++] = 8 * y + sum - y;
                    }
                }
            }
            return result;
        }
        unsigned category(int value)
        {
            unsigned magnitude = static_cast<unsigned>(std::abs(value)), count = 0;
            while (magnitude != 0)
            {
                ++count;
                magnitude >>= 1;
            }
            return count;
        }
        void amplitude(EntropyWriter& writer, int value, unsigned bits)
        {
            const int encoded = value < 0 ? value + ((1 << bits) - 1) : value;
            writer.put(static_cast<unsigned>(encoded), bits);
        }
        void entropyBlock(EntropyWriter& writer, const std::array<int, 64>& coefficients, int& previous_dc)
        {
            static const std::array<int, 64> order = zigzag();
            const int difference = coefficients[0] - previous_dc;
            previous_dc = coefficients[0];
            const unsigned dc_size = category(difference);
            if (dc_size > 11)
            {
                throw ComputationError("JPEG DC coefficient exceeds baseline range");
            }
            // Custom canonical tables: DC categories use four bits; all AC symbols eight.
            writer.put(dc_size, 4);
            amplitude(writer, difference, dc_size);
            unsigned zeros = 0;
            for (std::size_t i = 1; i < 64; ++i)
            {
                const int value = coefficients[static_cast<std::size_t>(order[i])];
                if (value == 0)
                {
                    ++zeros;
                    continue;
                }
                while (zeros >= 16)
                {
                    writer.put(1, 8);
                    zeros -= 16;
                } // ZRL table index.
                const unsigned size = category(value);
                if (size > 10)
                {
                    throw ComputationError("JPEG AC coefficient exceeds baseline range");
                }
                writer.put(2 + zeros * 10 + size - 1, 8);
                amplitude(writer, value, size);
                zeros = 0;
            }
            if (zeros != 0)
            {
                writer.put(0, 8);
            } // EOB table index.
        }
        std::array<double, 64> blockSamples(ConstImageView image, std::size_t left, std::size_t top, unsigned component)
        {
            std::array<double, 64> values{};
            for (std::size_t y = 0; y < 8; ++y)
            {
                const std::span<const std::uint8_t> row =
                    image.row<std::uint8_t>(std::min(top + y, image.height() - 1));
                for (std::size_t x = 0; x < 8; ++x)
                {
                    const std::size_t index = std::min(left + x, image.width() - 1) * image.bands();
                    double value = row[index];
                    if (image.bands() == 3)
                    {
                        const double r = row[index], g = row[index + 1], b = row[index + 2];
                        if (component == 0)
                        {
                            value = .299 * r + .587 * g + .114 * b;
                        }
                        if (component == 1)
                        {
                            value = 128 - .168736 * r - .331264 * g + .5 * b;
                        }
                        if (component == 2)
                        {
                            value = 128 + .5 * r - .418688 * g - .081312 * b;
                        }
                    }
                    values[y * 8 + x] = std::clamp(value, 0.0, 255.0) - 128;
                }
            }
            return values;
        }
        std::array<int, 64> transformBlock(const std::array<double, 64>& values, int quantizer)
        {
            static const std::array<double, 64> cosine = []() -> std::array<double, 64>
            {
                std::array<double, 64> table{};
                for (std::size_t u = 0; u < 8; ++u)
                {
                    for (std::size_t x = 0; x < 8; ++x)
                    {
                        table[u * 8 + x] =
                            std::cos((2 * static_cast<double>(x) + 1) * static_cast<double>(u) * std::numbers::pi / 16);
                    }
                }
                return table;
            }();
            std::array<double, 64> horizontal{};
            std::array<int, 64> coefficients{};
            for (std::size_t y = 0; y < 8; ++y)
            {
                for (std::size_t u = 0; u < 8; ++u)
                {
                    double sum = 0;
                    for (std::size_t x = 0; x < 8; ++x)
                    {
                        sum += values[y * 8 + x] * cosine[u * 8 + x];
                    }
                    horizontal[y * 8 + u] = .5 * (u == 0 ? 1 / std::numbers::sqrt2 : 1) * sum;
                }
            }
            for (std::size_t v = 0; v < 8; ++v)
            {
                for (std::size_t u = 0; u < 8; ++u)
                {
                    double sum = 0;
                    for (std::size_t y = 0; y < 8; ++y)
                    {
                        sum += horizontal[y * 8 + u] * cosine[v * 8 + y];
                    }
                    coefficients[v * 8 + u] =
                        static_cast<int>(std::round(.5 * (v == 0 ? 1 / std::numbers::sqrt2 : 1) * sum / quantizer));
                }
            }
            return coefficients;
        }
        void huffmanTables(WriteSink& sink)
        {
            sink.integer(0xffc4, 2);
            sink.integer(210, 2);
            sink.integer(0, 1);
            for (unsigned length = 1; length <= 16; ++length)
            {
                sink.integer(length == 4 ? 12 : 0, 1);
            }
            for (unsigned symbol = 0; symbol < 12; ++symbol)
            {
                sink.integer(symbol, 1);
            }
            sink.integer(0x10, 1);
            for (unsigned length = 1; length <= 16; ++length)
            {
                sink.integer(length == 8 ? 162 : 0, 1);
            }
            sink.integer(0, 1);
            sink.integer(0xf0, 1);
            for (unsigned run = 0; run < 16; ++run)
            {
                for (unsigned size = 1; size <= 10; ++size)
                {
                    sink.integer((run << 4) | size, 1);
                }
            }
        }
    } // namespace

    void writeJpeg(WriteSink& sink, ConstImageView image, int quality)
    {
        const int scale = quality < 50 ? 5000 / quality : 200 - 2 * quality;
        const int quantizer = std::clamp((16 * scale + 50) / 100, 1, 255);
        sink.integer(0xffd8, 2);
        sink.integer(0xffe0, 2);
        sink.integer(16, 2);
        const std::array<std::uint8_t, 14> jfif{'J', 'F', 'I', 'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0};
        sink.write(jfif);
        sink.integer(0xffdb, 2);
        sink.integer(67, 2);
        sink.integer(0, 1);
        for (unsigned i = 0; i < 64; ++i)
        {
            sink.integer(static_cast<unsigned>(quantizer), 1);
        }
        sink.integer(0xffc0, 2);
        sink.integer(8 + 3 * image.bands(), 2);
        sink.integer(8, 1);
        sink.integer(image.height(), 2);
        sink.integer(image.width(), 2);
        sink.integer(image.bands(), 1);
        for (std::size_t c = 0; c < image.bands(); ++c)
        {
            sink.integer(c + 1, 1);
            sink.integer(0x11, 1);
            sink.integer(0, 1);
        }
        huffmanTables(sink);
        sink.integer(0xffda, 2);
        sink.integer(6 + 2 * image.bands(), 2);
        sink.integer(image.bands(), 1);
        for (std::size_t c = 0; c < image.bands(); ++c)
        {
            sink.integer(c + 1, 1);
            sink.integer(0, 1);
        }
        sink.integer(0, 1);
        sink.integer(63, 1);
        sink.integer(0, 1);
        EntropyWriter writer(sink);
        std::array<int, 3> previous_dc{};
        for (std::size_t top = 0; top < image.height(); top += 8)
        {
            for (std::size_t left = 0; left < image.width(); left += 8)
            {
                for (unsigned c = 0; c < image.bands(); ++c)
                {
                    entropyBlock(writer, transformBlock(blockSamples(image, left, top, c), quantizer), previous_dc[c]);
                }
            }
        }
        writer.finish();
        sink.integer(0xffd9, 2);
    }
} // namespace placv::detail
