#pragma once

#include <array>
#include <stdexcept>

#include "../common.h"
#include "plamatch/image.h"

namespace plamatch::detail
{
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
                throw std::runtime_error("truncated image stream");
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
                throw std::runtime_error("truncated image segment");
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
        if (width == 0 || height == 0 || width > 100000 || height > 100000 || pixels > options.maxPixels ||
            checkedProduct(pixels, 3) > options.maxWorkingBytes)
        {
            throw std::runtime_error("image dimensions exceed decode limits");
        }
    }

    std::vector<std::uint8_t> inflateZlib(std::span<const std::uint8_t> bytes, std::size_t expected);
    Image decodePng(std::span<const std::uint8_t> bytes, const DecodeOptions& options);
    Image decodeJpeg(std::span<const std::uint8_t> bytes, const DecodeOptions& options);
    Image decodeBmp(std::span<const std::uint8_t> bytes, const DecodeOptions& options);

    inline bool isTiff(std::span<const std::uint8_t> bytes)
    {
        return bytes.size() >= 4 &&
               ((bytes[0] == 'I' && bytes[1] == 'I' && (bytes[2] == 42 || bytes[2] == 43) && bytes[3] == 0) ||
                (bytes[0] == 'M' && bytes[1] == 'M' && bytes[2] == 0 && (bytes[3] == 42 || bytes[3] == 43)));
    }

    inline bool isPnm(std::span<const std::uint8_t> bytes)
    {
        return bytes.size() >= 3 && bytes[0] == 'P' && bytes[1] >= '1' && bytes[1] <= '6';
    }
} // namespace plamatch::detail
