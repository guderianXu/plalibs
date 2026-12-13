#pragma once

#include "file.h"

namespace placv::detail
{
    class TiffDirectory
    {
    public:
        TiffDirectory(File& file, const ImageReadOptions& options, std::uint64_t offset = 0);
        std::uint64_t offset() const noexcept { return _offset; }
        std::uint64_t next() const noexcept { return _next; }
        std::size_t remaining() const noexcept { return _remaining; }
        bool has(unsigned tag) const
        {
            return _fields.contains(tag);
        }
        std::vector<std::uint64_t> values(unsigned tag);
        std::uint64_t scalar(unsigned tag, std::optional<std::uint64_t> fallback = {});
        std::vector<std::uint8_t> payload(unsigned tag);
        unsigned fieldType(unsigned tag) const;
        std::vector<double> doubles(unsigned tag);
        bool little() const noexcept
        {
            return _little;
        }
        bool big() const noexcept
        {
            return _big;
        }

    private:
        struct Field
        {
            unsigned type;
            std::uint64_t count;
            std::uint64_t valuePosition;
        };
        File& _file;
        std::uint64_t _offset = 0, _next = 0;
        bool _little = false;
        bool _big = false;
        std::size_t _remaining;
        std::map<unsigned, Field> _fields;
    };
    struct TiffOverview
    {
        Size size;
        std::uint64_t offset;
    };
    std::vector<TiffOverview> overviewDirectories(File& file, ImageReadOptions options);
} // namespace placv::detail
