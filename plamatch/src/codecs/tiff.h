#pragma once

#include <map>
#include <optional>

#include "samples.h"

namespace plamatch::detail::tiff
{
    struct Field
    {
        unsigned type = 0;
        std::uint64_t count = 0;
        std::size_t valuePosition = 0;
        bool bigTiff = false;
    };

    class Directory
    {
    public:
        Directory(std::span<const std::uint8_t> bytes, const DecodeOptions& options);
        bool has(unsigned tag) const
        {
            return _fields.contains(tag);
        }
        std::uint64_t scalar(unsigned tag, std::optional<std::uint64_t> fallback = {}) const;
        std::vector<std::uint64_t> integers(unsigned tag) const;
        std::span<const std::uint8_t> payload(unsigned tag) const;
        std::span<const std::uint8_t> take(std::uint64_t offset, std::uint64_t length) const;
        std::uint64_t integer(std::size_t position, unsigned size) const;
        bool littleEndian() const
        {
            return _little;
        }

    private:
        std::span<const std::uint8_t> _bytes;
        std::size_t _budget = 0;
        bool _little = false;
        std::map<unsigned, Field> _fields;
    };

    std::vector<std::uint8_t>
    decompress(std::span<const std::uint8_t> bytes, unsigned compression, std::size_t expected);
    void undoPredictor(std::vector<std::uint8_t>& bytes,
                       std::size_t width,
                       std::size_t height,
                       unsigned channels,
                       unsigned bits,
                       bool little);
} // namespace plamatch::detail::tiff
