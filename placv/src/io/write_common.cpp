#include <algorithm>
#include <array>
#include <utility>

#include "write_common.h"

namespace placv::detail
{
    WriteSink::WriteSink(std::filesystem::path path)
        : _path(std::move(path)), _stream(_path, std::ios::binary | std::ios::trunc)
    {
        if (!_stream.is_open())
        {
            throw ImageWriteError(IoErrorCode::OpenFailed, _path, "Cannot open output image for writing");
        }
    }
    void WriteSink::write(std::span<const std::byte> bytes)
    {
        if (bytes.size() > UINT64_MAX - _position)
        {
            throw ImageWriteError(IoErrorCode::ResourceLimit, _path, "Output size exceeds file offset range");
        }
        while (!bytes.empty())
        {
            const std::size_t count = std::min<std::size_t>(bytes.size(), 1024 * 1024);
            _stream.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(count));
            if (!_stream)
            {
                throw ImageWriteError(IoErrorCode::IoError, _path, "Failed while writing image data");
            }
            _position += count;
            bytes = bytes.subspan(count);
        }
    }
    void WriteSink::text(std::string_view text)
    {
        write(std::span<const std::byte>(reinterpret_cast<const std::byte*>(text.data()), text.size()));
    }
    void WriteSink::integer(std::uint64_t value, unsigned size, bool little)
    {
        std::array<std::uint8_t, 8> bytes{};
        for (unsigned i = 0; i < size; ++i)
        {
            bytes[i] = static_cast<std::uint8_t>(value >> (8 * (little ? i : size - i - 1)));
        }
        write(std::span<const std::uint8_t>(bytes.data(), size));
    }
    void WriteSink::padTo(std::uint64_t position)
    {
        if (position < _position)
        {
            throw ImageWriteError(IoErrorCode::InvalidData, _path, "Invalid output section ordering");
        }
        const std::array<std::uint8_t, 64> zero{};
        while (_position < position)
        {
            write(std::span<const std::uint8_t>(
                zero.data(), static_cast<std::size_t>(std::min<std::uint64_t>(64, position - _position))));
        }
    }
    void WriteSink::linkDirectory(std::uint64_t position, std::uint64_t directory)
    {
        const auto end = _stream.tellp();
        _stream.seekp(static_cast<std::streamoff>(position));
        const auto saved = _position;
        integer(directory, 8, true);
        _position = saved;
        _stream.seekp(end);
        _stream.flush();
        if (!_stream)
        {
            throw ImageWriteError(IoErrorCode::IoError, _path, "Failed to link BigTIFF directory");
        }
    }
    void WriteSink::finish()
    {
        _stream.flush();
        if (!_stream)
        {
            throw ImageWriteError(IoErrorCode::IoError, _path, "Failed to flush output image");
        }
        _stream.close();
        if (_stream.fail())
        {
            throw ImageWriteError(IoErrorCode::IoError, _path, "Failed to close output image");
        }
    }
    bool littleEndian(ByteOrder order)
    {
        if (order == ByteOrder::LittleEndian)
        {
            return true;
        }
        if (order == ByteOrder::BigEndian)
        {
            return false;
        }
        if (order == ByteOrder::Native)
        {
            static_assert(std::endian::native == std::endian::little || std::endian::native == std::endian::big);
            return std::endian::native == std::endian::little;
        }
        throw ArgumentError("Unknown output byte order");
    }
    std::string outputExtension(const std::filesystem::path& path)
    {
        std::string extension = path.extension().string();
        for (char& value : extension)
        {
            if (value >= 'A' && value <= 'Z')
            {
                value = static_cast<char>(value - 'A' + 'a');
            }
        }
        return extension;
    }
    std::span<const std::byte> binaryRow(ConstImageView image, std::size_t y)
    {
        switch (image.pixelType())
        {
        case PixelType::UInt8:
            return std::as_bytes(image.row<std::uint8_t>(y));
        case PixelType::Int8:
            return std::as_bytes(image.row<std::int8_t>(y));
        case PixelType::UInt16:
            return std::as_bytes(image.row<std::uint16_t>(y));
        case PixelType::Int16:
            return std::as_bytes(image.row<std::int16_t>(y));
        case PixelType::UInt32:
            return std::as_bytes(image.row<std::uint32_t>(y));
        case PixelType::Int32:
            return std::as_bytes(image.row<std::int32_t>(y));
        case PixelType::Float32:
            return std::as_bytes(image.row<float>(y));
        case PixelType::Float64:
            return std::as_bytes(image.row<double>(y));
        }
        throw ArgumentError("Unknown image pixel type");
    }
    void writeSamples(WriteSink& sink, std::span<const std::byte> row, std::size_t sample_size, bool little)
    {
        if (sample_size == 1 || little == (std::endian::native == std::endian::little))
        {
            sink.write(row);
            return;
        }
        std::vector<std::byte> swapped(row.begin(), row.end());
        for (std::size_t i = 0; i < row.size(); i += sample_size)
        {
            std::reverse(swapped.begin() + i, swapped.begin() + i + sample_size);
        }
        sink.write(swapped);
    }
} // namespace placv::detail
