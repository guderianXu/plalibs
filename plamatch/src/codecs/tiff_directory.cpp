#include <limits>

#include "tiff.h"

namespace plamatch::detail::tiff
{
    namespace
    {
        unsigned typeSize(unsigned type)
        {
            switch (type)
            {
            case 1:
            case 2:
            case 6:
            case 7:
                return 1;
            case 3:
            case 8:
                return 2;
            case 4:
            case 9:
            case 11:
            case 13:
                return 4;
            case 5:
            case 10:
            case 12:
            case 16:
            case 17:
            case 18:
                return 8;
            default:
                throw std::runtime_error("unsupported TIFF field type");
            }
        }
    } // namespace

    std::span<const std::uint8_t> Directory::take(std::uint64_t offset, std::uint64_t length) const
    {
        if (offset > _bytes.size() || length > _bytes.size() - offset)
        {
            throw std::runtime_error("TIFF field/block offset exceeds input");
        }
        return _bytes.subspan(static_cast<std::size_t>(offset), static_cast<std::size_t>(length));
    }

    std::uint64_t Directory::integer(std::size_t position, unsigned size) const
    {
        const auto bytes = take(position, size);
        std::uint64_t value = 0;
        for (unsigned i = 0; i < size; ++i)
        {
            value |= std::uint64_t(bytes[_little ? i : size - i - 1]) << (8 * i);
        }
        return value;
    }

    Directory::Directory(std::span<const std::uint8_t> bytes, const DecodeOptions& options)
        : _bytes(bytes), _budget(options.maxWorkingBytes)
    {
        if (!isTiff(bytes))
        {
            throw std::runtime_error("invalid TIFF signature");
        }
        _little = bytes[0] == 'I';
        const bool big = integer(2, 2) == 43;
        if (big && (integer(4, 2) != 8 || integer(6, 2) != 0))
        {
            throw std::runtime_error("invalid BigTIFF offset size/reserved field");
        }
        const auto offset = integer(big ? 8 : 4, big ? 8 : 4);
        if (offset < (big ? 16U : 8U))
        {
            throw std::runtime_error("invalid TIFF first IFD offset");
        }
        take(offset, big ? 8 : 2);
        const auto count = integer(static_cast<std::size_t>(offset), big ? 8 : 2);
        const auto entry_size = big ? 20U : 12U;
        if (count > 65536 || count > _budget / (sizeof(Field) + 64))
        {
            throw std::runtime_error("TIFF IFD entry count exceeds limit");
        }
        const auto entry_start = offset + (big ? 8 : 2);
        take(entry_start, count * entry_size + (big ? 8 : 4));
        for (std::uint64_t i = 0; i < count; ++i)
        {
            const auto position = static_cast<std::size_t>(entry_start + i * entry_size);
            const auto tag = static_cast<unsigned>(integer(position, 2));
            Field field{static_cast<unsigned>(integer(position + 2, 2)),
                        integer(position + 4, big ? 8 : 4),
                        position + (big ? 12 : 8),
                        big};
            if (!_fields.emplace(tag, field).second)
            {
                throw std::runtime_error("duplicate TIFF tag");
            }
        }
    }

    std::span<const std::uint8_t> Directory::payload(unsigned tag) const
    {
        const auto found = _fields.find(tag);
        if (found == _fields.end())
        {
            throw std::runtime_error("required TIFF tag missing: " + std::to_string(tag));
        }
        const auto& field = found->second;
        const auto size = typeSize(field.type);
        if (field.count > std::numeric_limits<std::size_t>::max() / size)
        {
            throw std::runtime_error("TIFF field length overflow");
        }
        const auto length = field.count * size;
        const auto offset = length <= (field.bigTiff ? 8U : 4U) ? field.valuePosition
                                                                : integer(field.valuePosition, field.bigTiff ? 8 : 4);
        return take(offset, length);
    }

    std::vector<std::uint64_t> Directory::integers(unsigned tag) const
    {
        const auto found = _fields.find(tag);
        if (found == _fields.end())
        {
            throw std::runtime_error("required TIFF tag missing: " + std::to_string(tag));
        }
        const auto& field = found->second;
        if (field.type != 1 && field.type != 3 && field.type != 4 && field.type != 13 && field.type != 16 &&
            field.type != 18)
        {
            throw std::runtime_error("TIFF tag must use an unsigned integer type: " + std::to_string(tag));
        }
        if (field.count > _budget / sizeof(std::uint64_t))
        {
            throw std::runtime_error("TIFF tag array exceeds budget");
        }
        const auto bytes = payload(tag);
        const auto size = typeSize(field.type);
        std::vector<std::uint64_t> values(static_cast<std::size_t>(field.count));
        for (std::size_t i = 0; i < values.size(); ++i)
        {
            for (unsigned b = 0; b < size; ++b)
            {
                values[i] |= std::uint64_t(bytes[i * size + (_little ? b : size - b - 1)]) << (8 * b);
            }
        }
        return values;
    }

    std::uint64_t Directory::scalar(unsigned tag, std::optional<std::uint64_t> fallback) const
    {
        const auto found = _fields.find(tag);
        if (found == _fields.end() && fallback)
        {
            return *fallback;
        }
        if (found == _fields.end() || found->second.count != 1)
        {
            throw std::runtime_error("missing or non-scalar TIFF tag: " + std::to_string(tag));
        }
        return integers(tag).front();
    }
} // namespace plamatch::detail::tiff
