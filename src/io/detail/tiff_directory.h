#pragma once

#include "file.h"

namespace placv::detail
{
    class TiffDirectory
    {
    public:
        TiffDirectory(File& file, const ImageReadOptions& options);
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
        bool _little = false;
        bool _big = false;
        std::size_t _remaining;
        std::map<unsigned, Field> _fields;
    };
} // namespace placv::detail
