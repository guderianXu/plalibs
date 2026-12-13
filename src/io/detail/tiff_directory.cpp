#include <algorithm>
#include <bit>
#include <set>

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

    TiffDirectory::TiffDirectory(File& file, const ImageReadOptions& options, std::uint64_t offset)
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
        const auto ifd = offset ? offset : integer(file.read(_big ? 8 : 4, _big ? 8 : 4), _little);
        _offset = ifd;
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
        _next = integer(file.read(addOffset(start, count * entry_size), _big ? 8 : 4), _little);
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

    std::vector<TiffOverview> overviewDirectories(File& file, ImageReadOptions options)
    {
        TiffDirectory root(file, options);
        const auto width = root.scalar(256), height = root.scalar(257), bands = root.scalar(277, 1);
        std::set<std::uint64_t> visited{root.offset()};
        std::vector<std::pair<std::uint64_t, bool>> queue;
        std::vector<TiffOverview> result;
        auto enqueue = [&](std::uint64_t offset, bool child)
        {
            if (offset == 0)
            {
                return;
            }
            if (!visited.insert(offset).second)
            {
                file.fail(IoErrorCode::InvalidData, "Repeated TIFF directory offset");
            }
            if (visited.size() > 1024)
            {
                file.fail(IoErrorCode::ResourceLimit, "Too many TIFF directories");
            }
            queue.emplace_back(offset, child);
        };
        auto links = [&](TiffDirectory& directory, bool child)
        {
            enqueue(directory.next(), child);
            if (directory.has(330))
            {
                for (const auto offset : directory.values(330))
                {
                    enqueue(offset, true);
                }
            }
            options.maxHeaderBytes = directory.remaining();
        };
        links(root, false);
        for (std::size_t index = 0; index < queue.size(); ++index)
        {
            const auto [offset, child] = queue[index];
            TiffDirectory directory(file, options, offset);
            const auto flags = directory.scalar(254, 0);
            // An ordinary page begins a different image. Never use its thumbnails or masks.
            if (!child && !(flags & 5) && directory.scalar(255, 1) != 2)
            {
                continue;
            }
            if (!(flags & 4) && directory.scalar(262, 1) != 4 && directory.scalar(277, 1) == bands)
            {
                const auto w = directory.scalar(256), h = directory.scalar(257);
                if (w && h && w <= width && h <= height && (w < width || h < height) &&
                    w <= SIZE_MAX && h <= SIZE_MAX)
                {
                    result.push_back({{static_cast<std::size_t>(w), static_cast<std::size_t>(h)}, offset});
                }
            }
            links(directory, child);
        }
        std::stable_sort(result.begin(), result.end(), [](const auto& a, const auto& b)
        {
            return a.size.width != b.size.width ? a.size.width > b.size.width : a.size.height > b.size.height;
        });
        return result;
    }
} // namespace placv::detail
