#pragma once

#include <bit>
#include <cstdint>
#include <fstream>
#include <span>
#include <string_view>
#include <vector>

#include "placv/io/image_writer.h"

namespace placv::detail
{
    class WriteSink
    {
    public:
        explicit WriteSink(std::filesystem::path path);
        void write(std::span<const std::byte> bytes);
        void write(std::span<const std::uint8_t> bytes)
        {
            write(std::as_bytes(bytes));
        }
        void text(std::string_view text);
        void integer(std::uint64_t value, unsigned size, bool little = false);
        void padTo(std::uint64_t position);
        void finish();
        void linkDirectory(std::uint64_t position, std::uint64_t directory);
        std::uint64_t position() const noexcept
        {
            return _position;
        }
        const std::filesystem::path& path() const noexcept
        {
            return _path;
        }

    private:
        std::filesystem::path _path;
        std::ofstream _stream;
        std::uint64_t _position = 0;
    };
    bool littleEndian(ByteOrder order);
    std::string outputExtension(const std::filesystem::path& path);
    std::span<const std::byte> binaryRow(ConstImageView image, std::size_t y);
    void writeSamples(WriteSink& sink, std::span<const std::byte> row, std::size_t sample_size, bool little);
    void writePng(WriteSink& sink, ConstImageView image);
    void writeJpeg(WriteSink& sink, ConstImageView image, int quality);
    void writeTiff(WriteSink& sink, ConstImageView image, bool little, bool force_big, const ImageMetadata* metadata);
    void writePlain(WriteSink& sink, ConstImageView image, ImageFormat format, const ImageWriteOptions& options);
} // namespace placv::detail
