#pragma once

#include <array>
#include <bit>
#include <fstream>
#include <span>

#include "placv/io/image_reader.h"

namespace placv::detail
{
    std::size_t checkedProduct(std::size_t a, std::size_t b);
    std::uint64_t addOffset(std::uint64_t a, std::uint64_t b);
    std::uint64_t integer(std::span<const std::uint8_t> bytes, bool little);
    void nativeEndian(std::span<std::byte> bytes, std::size_t sample_size, ByteOrder order);

    class File
    {
    public:
        explicit File(std::filesystem::path path);
        [[noreturn]] void fail(IoErrorCode code, const std::string& detail) const;
        void read(std::uint64_t offset, std::span<std::byte> output);
        std::vector<std::uint8_t> read(std::uint64_t offset, std::size_t size);
        std::uint64_t size() const noexcept
        {
            return _size;
        }
        const std::filesystem::path& path() const noexcept
        {
            return _path;
        }
        void require(std::uint64_t offset, std::uint64_t length) const;

    private:
        std::filesystem::path _path;
        std::ifstream _stream;
        std::uint64_t _size = 0;
    };

    class Tokens
    {
    public:
        Tokens(File& file, std::uint64_t offset, std::size_t limit) : _file(file), _position(offset), _limit(limit)
        {
        }
        std::string next();
        std::size_t number();
        std::uint64_t position() const noexcept
        {
            return _position;
        }
        /// Consume exactly one raster separator, treating CRLF as a single line ending.
        void rasterSeparator();

    private:
        int peek();
        int get();
        File& _file;
        std::uint64_t _position;
        std::size_t _limit;
        std::size_t _consumed = 0;
        std::array<std::uint8_t, 4096> _buffer{};
        std::size_t _bufferSize = 0;
        std::uint64_t _bufferStart = 0;
    };
} // namespace placv::detail
