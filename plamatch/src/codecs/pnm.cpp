#include <charconv>
#include <string_view>

#include "samples.h"

namespace plamatch::detail
{
    namespace
    {
        bool whitespace(std::uint8_t value)
        {
            return value == ' ' || value == '\t' || value == '\n' || value == '\r' || value == '\v' || value == '\f';
        }

        class Tokens
        {
        public:
            explicit Tokens(std::span<const std::uint8_t> bytes) : _bytes(bytes)
            {
            }

            void skip()
            {
                while (_position < _bytes.size())
                {
                    if (whitespace(_bytes[_position]))
                    {
                        ++_position;
                    }
                    else if (_bytes[_position] == '#')
                    {
                        comment();
                    }
                    else
                    {
                        return;
                    }
                }
            }

            std::string_view token()
            {
                skip();
                const auto start = _position;
                while (_position < _bytes.size() && !whitespace(_bytes[_position]) && _bytes[_position] != '#')
                {
                    ++_position;
                }
                if (start == _position || _position - start > 64)
                {
                    throw std::runtime_error("invalid/truncated PNM header or sample");
                }
                return {reinterpret_cast<const char*>(_bytes.data() + start), _position - start};
            }

            std::size_t number()
            {
                const auto text = token();
                std::size_t value = 0;
                const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
                if (result.ec != std::errc{} || result.ptr != text.data() + text.size())
                {
                    throw std::runtime_error("invalid PNM unsigned integer");
                }
                return value;
            }

            unsigned bit()
            {
                skip();
                if (_position >= _bytes.size() || (_bytes[_position] != '0' && _bytes[_position] != '1'))
                {
                    throw std::runtime_error("invalid/truncated PBM bit");
                }
                return _bytes[_position++] - '0';
            }

            std::span<const std::uint8_t> binary()
            {
                // Exactly one separator (CRLF also accepted); raster bytes may themselves be whitespace/#.
                if (_position < _bytes.size() && _bytes[_position] == '#')
                {
                    comment();
                }
                if (_position >= _bytes.size() || !whitespace(_bytes[_position]))
                {
                    throw std::runtime_error("PNM raster separator missing");
                }
                const auto separator = _bytes[_position++];
                if (separator == '\r' && _position < _bytes.size() && _bytes[_position] == '\n')
                {
                    ++_position;
                }
                return _bytes.subspan(_position);
            }

            void requireEnd()
            {
                skip();
                if (_position != _bytes.size())
                {
                    throw std::runtime_error("PNM trailing image/data unsupported");
                }
            }

        private:
            void comment()
            {
                while (_position < _bytes.size() && _bytes[_position] != '\r' && _bytes[_position] != '\n')
                {
                    ++_position;
                }
            }
            std::span<const std::uint8_t> _bytes;
            std::size_t _position = 0;
        };
    } // namespace

    SampleImage decodePnm(std::span<const std::uint8_t> bytes, const DecodeOptions& options)
    {
        Tokens input(bytes);
        const auto magic = input.token();
        if (magic.size() != 2 || magic[0] != 'P' || magic[1] < '1' || magic[1] > '6')
        {
            throw std::runtime_error("unsupported PNM magic; expected P1..P6");
        }
        const unsigned kind = magic[1] - '0';
        const auto width = input.number(), height = input.number();
        const auto maximum = kind == 1 || kind == 4 ? 1 : input.number();
        if (maximum == 0 || maximum > 65535)
        {
            throw std::runtime_error("PNM maxval must be in [1,65535]");
        }
        const std::size_t channels = kind == 3 || kind == 6 ? 3 : 1;
        sampleStorage(width, height, channels, options);
        const auto count = checkedProduct(checkedProduct(width, height), channels);
        SampleImage output{width, height, channels, std::vector<float>(count)};
        if (kind <= 3)
        {
            for (auto& sample : output.values)
            {
                const auto value = kind == 1 ? input.bit() : input.number();
                if (value > maximum)
                {
                    throw std::runtime_error("PNM sample exceeds maxval");
                }
                sample = kind == 1 ? 1.0F - static_cast<float>(value) : static_cast<float>(double(value) / maximum);
            }
            input.requireEnd();
            return output;
        }
        const auto data = input.binary();
        if (kind == 4)
        {
            const auto stride = (width + 7) / 8;
            if (data.size() != checkedProduct(stride, height))
            {
                throw std::runtime_error("PBM raster size mismatch");
            }
            for (std::size_t y = 0; y < height; ++y)
            {
                for (std::size_t x = 0; x < width; ++x)
                {
                    output.values[y * width + x] = 1.0F - ((data[y * stride + x / 8] >> (7 - x % 8)) & 1U);
                }
            }
            return output;
        }
        const auto bytes_per_sample = maximum > 255 ? 2U : 1U;
        if (data.size() != checkedProduct(count, bytes_per_sample))
        {
            throw std::runtime_error("PNM raster size mismatch");
        }
        for (std::size_t i = 0; i < count; ++i)
        {
            const unsigned value = bytes_per_sample == 1 ? data[i] : (unsigned(data[2 * i]) << 8) | data[2 * i + 1];
            if (value > maximum)
            {
                throw std::runtime_error("PNM sample exceeds maxval");
            }
            output.values[i] = static_cast<float>(double(value) / maximum);
        }
        return output;
    }
} // namespace plamatch::detail
