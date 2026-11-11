#pragma once

#include <array>

#include "../detail/file.h"

namespace placv::detail::codec
{
    /// Private options for the project's standalone entropy decoders.
    struct DecodeOptions
    {
        std::size_t maxPixels = 100'000'000;
        std::size_t maxWorkingBytes = 1024ULL * 1024 * 1024;
    };

    class Bytes
    {
    public:
        explicit Bytes(std::span<const std::uint8_t> data) : _data(data)
        {
        }
        std::size_t remaining() const
        {
            return _data.size() - _position;
        }
        std::uint8_t byte()
        {
            if (remaining() == 0)
            {
                throw ComputationError("Truncated image stream");
            }
            return _data[_position++];
        }
        std::uint16_t be16()
        {
            const auto a = byte();
            return static_cast<std::uint16_t>((a << 8) | byte());
        }
        std::uint32_t be32()
        {
            const auto a = be16();
            return (std::uint32_t(a) << 16) | be16();
        }
        std::span<const std::uint8_t> take(std::size_t length)
        {
            if (length > remaining())
            {
                throw ComputationError("Truncated image segment");
            }
            const auto result = _data.subspan(_position, length);
            _position += length;
            return result;
        }

    private:
        std::span<const std::uint8_t> _data;
        std::size_t _position = 0;
    };

    inline void checkImageSize(std::size_t width, std::size_t height, const DecodeOptions& options)
    {
        const auto pixels = checkedProduct(width, height);
        if (width == 0 || height == 0 || pixels > options.maxPixels ||
            checkedProduct(pixels, 3) > options.maxWorkingBytes)
        {
            throw ComputationError("Image dimensions exceed decode limits");
        }
    }

    std::vector<std::uint8_t> inflateZlib(std::span<const std::uint8_t> bytes, std::size_t expected);
    void decodeJpeg(std::span<const std::uint8_t> bytes, const DecodeOptions& options, Image& output);
    void decodePng(std::span<const std::uint8_t> bytes, const DecodeOptions& options, Image& output);
    std::uint32_t crc32(std::span<const std::uint8_t> bytes);
} // namespace placv::detail::codec
