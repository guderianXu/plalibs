#include <bit>

#include "tiff_directory.h"

namespace placv::detail
{
    namespace
    {
        std::size_t fieldSize(unsigned type)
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
                throw ComputationError("Unsupported TIFF field type");
            }
        }
    } // namespace

    TiffDirectory::TiffDirectory(File& file, const ImageReadOptions& options)
        : _file(file), _remaining(options.maxHeaderBytes)
    {
        const auto header = file.read(0, 8);
        _little = header[0] == 'I';
        const auto magic = integer(std::span(header).subspan(2, 2), _little);
        if ((header[0] != 'I' || header[1] != 'I') && (header[0] != 'M' || header[1] != 'M'))
        {
            file.fail(IoErrorCode::InvalidData, "Invalid TIFF byte order");
        }
        if (magic != 42 && magic != 43)
        {
            file.fail(IoErrorCode::InvalidData, "Invalid TIFF version");
        }
        _big = magic == 43;
        if (_big && (integer(std::span(header).subspan(4, 2), _little) != 8 ||
                     integer(std::span(header).subspan(6, 2), _little) != 0))
        {
            file.fail(IoErrorCode::InvalidData, "Invalid BigTIFF header");
        }
        const auto ifd = integer(file.read(_big ? 8 : 4, _big ? 8 : 4), _little);
        if (ifd < (_big ? 16U : 8U))
        {
            file.fail(IoErrorCode::InvalidData, "Invalid TIFF first directory offset");
        }
        const auto count = integer(file.read(ifd, _big ? 8 : 2), _little);
        const std::size_t entry_size = _big ? 20 : 12;
        if (count > _remaining / (entry_size + sizeof(Field) + 64))
        {
            file.fail(IoErrorCode::ResourceLimit, "TIFF directory exceeds header budget");
        }
        _remaining -= static_cast<std::size_t>(count) * (entry_size + sizeof(Field) + 64);
        const auto start = addOffset(ifd, _big ? 8 : 2);
        file.require(start, addOffset(count * entry_size, _big ? 8 : 4));
        for (std::uint64_t i = 0; i < count; ++i)
        {
            const auto entry = file.read(addOffset(start, i * entry_size), entry_size);
            const auto tag = static_cast<unsigned>(integer(std::span(entry).first(2), _little));
            const Field field{static_cast<unsigned>(integer(std::span(entry).subspan(2, 2), _little)),
                              integer(std::span(entry).subspan(4, _big ? 8 : 4), _little),
                              addOffset(start, i * entry_size + (_big ? 12 : 8))};
            if (!_fields.emplace(tag, field).second)
            {
                file.fail(IoErrorCode::InvalidData, "Duplicate TIFF tag");
            }
        }
    }

    std::vector<std::uint8_t> TiffDirectory::payload(unsigned tag)
    {
        const auto found = _fields.find(tag);
        if (found == _fields.end())
        {
            _file.fail(IoErrorCode::InvalidData, "Required TIFF tag missing: " + std::to_string(tag));
        }
        const auto& field = found->second;
        const auto size = fieldSize(field.type);
        if (field.count > _remaining / size)
        {
            _file.fail(IoErrorCode::ResourceLimit, "TIFF field exceeds header budget");
        }
        const auto length = static_cast<std::size_t>(field.count) * size;
        _remaining -= length;
        const auto offset = length <= (_big ? 8U : 4U)
                                ? field.valuePosition
                                : integer(_file.read(field.valuePosition, _big ? 8 : 4), _little);
        return _file.read(offset, length);
    }

    std::vector<std::uint64_t> TiffDirectory::values(unsigned tag)
    {
        const auto found = _fields.find(tag);
        if (found == _fields.end())
        {
            _file.fail(IoErrorCode::InvalidData, "Required TIFF tag missing: " + std::to_string(tag));
        }
        const auto type = found->second.type;
        if (type != 1 && type != 3 && type != 4 && type != 13 && type != 16 && type != 18)
        {
            _file.fail(IoErrorCode::InvalidData, "TIFF integer tag has noninteger type: " + std::to_string(tag));
        }
        if (found->second.count > _remaining / 8)
        {
            _file.fail(IoErrorCode::ResourceLimit, "TIFF integer table exceeds header budget");
        }
        _remaining -= static_cast<std::size_t>(found->second.count) * 8;
        const auto data = payload(tag);
        const auto size = fieldSize(type);
        std::vector<std::uint64_t> result(data.size() / size);
        for (std::size_t i = 0; i < result.size(); ++i)
        {
            result[i] = integer(std::span(data).subspan(i * size, size), _little);
        }
        return result;
    }

    unsigned TiffDirectory::fieldType(unsigned tag) const
    {
        const std::map<unsigned, Field>::const_iterator found = _fields.find(tag);
        if (found == _fields.end())
        {
            _file.fail(IoErrorCode::InvalidData, "Required TIFF tag missing: " + std::to_string(tag));
        }
        return found->second.type;
    }

    std::vector<double> TiffDirectory::doubles(unsigned tag)
    {
        if (fieldType(tag) != 12)
        {
            _file.fail(IoErrorCode::InvalidData, "GeoTIFF coordinate/parameter tag must have DOUBLE type");
        }
        const Field& field = _fields.at(tag);
        if (field.count == 0)
        {
            _file.fail(IoErrorCode::InvalidData, "GeoTIFF DOUBLE table must not be empty");
        }
        if (field.count > _remaining / 8)
        {
            _file.fail(IoErrorCode::ResourceLimit, "GeoTIFF DOUBLE table exceeds header budget");
        }
        _remaining -= static_cast<std::size_t>(field.count) * 8;
        const std::vector<std::uint8_t> data = payload(tag);
        std::vector<double> result(data.size() / 8);
        for (std::size_t i = 0; i < result.size(); ++i)
        {
            result[i] = std::bit_cast<double>(integer(std::span(data).subspan(i * 8, 8), _little));
        }
        return result;
    }

    std::uint64_t TiffDirectory::scalar(unsigned tag, std::optional<std::uint64_t> fallback)
    {
        if (!has(tag) && fallback)
        {
            return *fallback;
        }
        const auto result = values(tag);
        if (result.size() != 1)
        {
            _file.fail(IoErrorCode::InvalidData, "TIFF tag must be scalar: " + std::to_string(tag));
        }
        return result.front();
    }
} // namespace placv::detail
