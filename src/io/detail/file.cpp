#include <algorithm>
#include <charconv>
#include <limits>

#include "file.h"

namespace placv::detail
{
    std::size_t checkedProduct(std::size_t a, std::size_t b)
    {
        if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b)
        {
            throw ResourceError("Image/storage dimensions overflow");
        }
        return a * b;
    }

    std::uint64_t addOffset(std::uint64_t a, std::uint64_t b)
    {
        if (a > std::numeric_limits<std::uint64_t>::max() - b)
        {
            throw ResourceError("Image file offset overflow");
        }
        return a + b;
    }

    std::uint64_t integer(std::span<const std::uint8_t> bytes, bool little)
    {
        if (bytes.empty() || bytes.size() > 8)
        {
            throw ArgumentError("Invalid file integer width");
        }
        std::uint64_t value = 0;
        for (std::size_t i = 0; i < bytes.size(); ++i)
        {
            value |= std::uint64_t(bytes[little ? i : bytes.size() - i - 1]) << (8 * i);
        }
        return value;
    }

    void nativeEndian(std::span<std::byte> bytes, std::size_t sample_size, ByteOrder order)
    {
        static_assert(std::endian::native == std::endian::little || std::endian::native == std::endian::big);
        const bool swap = (order == ByteOrder::LittleEndian && std::endian::native == std::endian::big) ||
                          (order == ByteOrder::BigEndian && std::endian::native == std::endian::little);
        if (!swap || sample_size == 1)
        {
            return;
        }
        for (std::size_t i = 0; i < bytes.size(); i += sample_size)
        {
            std::reverse(bytes.begin() + static_cast<std::ptrdiff_t>(i),
                         bytes.begin() + static_cast<std::ptrdiff_t>(i + sample_size));
        }
    }

    File::File(std::filesystem::path path) : _path(std::move(path)), _stream(_path, std::ios::binary | std::ios::ate)
    {
        if (!_stream)
        {
            fail(IoErrorCode::OpenFailed, "Cannot open image for reading");
        }
        const auto size = _stream.tellg();
        if (size < 0)
        {
            fail(IoErrorCode::IoError, "Cannot determine image file size");
        }
        _size = static_cast<std::uint64_t>(size);
    }

    void File::fail(IoErrorCode code, const std::string& detail) const
    {
        throw ImageReadError(code, _path, detail);
    }

    void File::require(std::uint64_t offset, std::uint64_t length) const
    {
        if (offset > _size || length > _size - offset)
        {
            fail(IoErrorCode::TruncatedData, "Image data extends beyond end of file");
        }
    }

    void File::read(std::uint64_t offset, std::span<std::byte> output)
    {
        require(offset, output.size());
        if (output.empty())
        {
            return;
        }
        _stream.clear();
        _stream.seekg(static_cast<std::streamoff>(offset));
        if (!_stream)
        {
            fail(IoErrorCode::IoError, "Cannot seek image data");
        }
        std::size_t done = 0;
        while (done < output.size())
        {
            const auto count = std::min<std::size_t>(output.size() - done, 1024 * 1024);
            if (!_stream.read(reinterpret_cast<char*>(output.data() + done), static_cast<std::streamsize>(count)))
            {
                fail(IoErrorCode::IoError, "Cannot read image data (file may have changed)");
            }
            done += count;
        }
    }

    std::vector<std::uint8_t> File::read(std::uint64_t offset, std::size_t size)
    {
        require(offset, size);
        std::vector<std::uint8_t> result(size);
        read(offset, std::as_writable_bytes(std::span(result)));
        return result;
    }

    namespace
    {
        bool whitespace(int ch)
        {
            return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
        }
    } // namespace

    int Tokens::peek()
    {
        if (_position >= _file.size())
        {
            return -1;
        }
        if (_bufferSize == 0 || _position < _bufferStart || _position - _bufferStart >= _bufferSize)
        {
            _bufferStart = _position;
            _bufferSize = static_cast<std::size_t>(std::min<std::uint64_t>(_buffer.size(), _file.size() - _position));
            _file.read(_position, std::as_writable_bytes(std::span(_buffer).first(_bufferSize)));
        }
        return _buffer[static_cast<std::size_t>(_position - _bufferStart)];
    }

    int Tokens::get()
    {
        const auto value = peek();
        if (value < 0)
        {
            _file.fail(IoErrorCode::TruncatedData, "Unexpected end of textual image header/data");
        }
        if (_consumed >= _limit)
        {
            _file.fail(IoErrorCode::ResourceLimit, "Textual image scan exceeds byte budget");
        }
        ++_position;
        ++_consumed;
        return value;
    }

    std::string Tokens::next()
    {
        for (;;)
        {
            while (whitespace(peek()))
            {
                get();
            }
            if (peek() != '#')
            {
                break;
            }
            while (peek() >= 0 && peek() != '\n' && peek() != '\r')
            {
                get();
            }
        }
        std::string result;
        while (peek() >= 0 && !whitespace(peek()) && peek() != '#')
        {
            if (result.size() >= 256)
            {
                _file.fail(IoErrorCode::InvalidData, "Image token exceeds 256 characters");
            }
            result.push_back(static_cast<char>(get()));
        }
        if (result.empty())
        {
            _file.fail(IoErrorCode::TruncatedData, "Missing textual image value");
        }
        return result;
    }

    std::size_t Tokens::number()
    {
        const auto token = next();
        std::size_t value = 0;
        const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), value);
        if (error != std::errc{} || end != token.data() + token.size())
        {
            _file.fail(IoErrorCode::InvalidData, "Invalid unsigned image value: " + token);
        }
        return value;
    }

    void Tokens::rasterSeparator()
    {
        if (!whitespace(peek()))
        {
            _file.fail(IoErrorCode::InvalidData, "Missing binary raster separator");
        }
        if (get() == '\r' && peek() == '\n')
        {
            get();
        }
    }
} // namespace placv::detail
