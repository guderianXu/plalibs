#include <algorithm>

#include "write_common.h"
#include "write_tiff_metadata.h"

namespace placv::detail
{
    namespace
    {
        using Tag = TiffTag;
        std::uint64_t add(std::uint64_t a, std::uint64_t b)
        {
            if (b > UINT64_MAX - a)
            {
                throw ResourceError("TIFF file size overflows");
            }
            return a + b;
        }
        std::uint64_t align8(std::uint64_t value)
        {
            return add(value, 7) & ~std::uint64_t{7};
        }
        std::vector<std::uint8_t> encoded(std::uint64_t value, unsigned size, bool little, std::size_t count = 1)
        {
            std::vector<std::uint8_t> data;
            data.reserve(count * size);
            for (std::size_t n = 0; n < count; ++n)
            {
                for (unsigned i = 0; i < size; ++i)
                {
                    data.push_back(static_cast<std::uint8_t>(value >> (8 * (little ? i : size - i - 1))));
                }
            }
            return data;
        }
        std::vector<Tag> tags(ConstImageView image, bool big, bool little, const ImageMetadata* metadata)
        {
            const unsigned long_size = big ? 8 : 4;
            const std::uint16_t long_type = big ? 16 : 4;
            const bool rgb = image.bands() == 3 || image.bands() == 4;
            const std::size_t base_bands = rgb ? 3 : 1;
            std::uint64_t sample_format = 1;
            if (image.pixelType() == PixelType::Int8 || image.pixelType() == PixelType::Int16 ||
                image.pixelType() == PixelType::Int32)
            {
                sample_format = 2;
            }
            if (image.pixelType() == PixelType::Float32 || image.pixelType() == PixelType::Float64)
            {
                sample_format = 3;
            }
            std::vector<Tag> result{
                {256, long_type, 1, encoded(image.width(), long_size, little)},
                {257, long_type, 1, encoded(image.height(), long_size, little)},
                {258, 3, image.bands(), encoded(8 * pixelTypeSize(image.pixelType()), 2, little, image.bands())},
                {259, 3, 1, encoded(1, 2, little)},
                {262, 3, 1, encoded(rgb ? 2 : 1, 2, little)},
                {273, long_type, 1, encoded(0, long_size, little)},
                {277, 3, 1, encoded(image.bands(), 2, little)},
                {278, long_type, 1, encoded(image.height(), long_size, little)},
                {279, long_type, 1, encoded(image.info().byteCount(), long_size, little)},
                {284, 3, 1, encoded(1, 2, little)},
                {339, 3, image.bands(), encoded(sample_format, 2, little, image.bands())}};
            if (image.bands() > base_bands)
            {
                const std::size_t extra_count = image.bands() - base_bands;
                const bool alpha = image.bands() == 2 || image.bands() == 4;
                result.push_back({338, 3, extra_count, encoded(alpha ? 2 : 0, 2, little, extra_count)});
                std::sort(result.begin(), result.end(), [](const Tag& a, const Tag& b) -> bool { return a.id < b.id; });
            }
            if (metadata)
            {
                std::vector<Tag> spatial = tiffMetadataTags(*metadata, little);
                for (Tag& tag : spatial)
                {
                    result.push_back(std::move(tag));
                }
            }
            std::sort(result.begin(), result.end(), [](const Tag& a, const Tag& b) -> bool { return a.id < b.id; });
            return result;
        }
        std::uint64_t layout(std::vector<Tag>& entries, bool big)
        {
            const std::uint64_t header = big ? 16 : 8;
            const std::uint64_t count_size = big ? 8 : 2;
            const std::uint64_t entry_size = big ? 20 : 12;
            const std::uint64_t field_size = big ? 8 : 4;
            std::uint64_t position = header + count_size + entry_size * entries.size() + field_size;
            for (Tag& tag : entries)
            {
                if (tag.data.size() > field_size)
                {
                    position = align8(position);
                    tag.offset = position;
                    position = add(position, tag.data.size());
                }
            }
            return align8(position);
        }
    } // namespace

    void writeTiff(WriteSink& sink, ConstImageView image, bool little, bool force_big, const ImageMetadata* metadata)
    {
        bool big = force_big || image.width() > UINT32_MAX || image.height() > UINT32_MAX ||
                   image.info().byteCount() > UINT32_MAX;
        std::vector<Tag> entries = tags(image, big, little, metadata);
        std::uint64_t pixels = layout(entries, big);
        if (!big && add(pixels, image.info().byteCount()) > UINT32_MAX)
        {
            big = true;
            entries = tags(image, true, little, metadata);
            pixels = layout(entries, true);
        }
        static_cast<void>(add(pixels, image.info().byteCount()));
        for (Tag& tag : entries)
        {
            if (tag.id == 273)
            {
                tag.data = encoded(pixels, big ? 8 : 4, little);
            }
        }
        sink.text(little ? "II" : "MM");
        sink.integer(big ? 43 : 42, 2, little);
        if (big)
        {
            sink.integer(8, 2, little);
            sink.integer(0, 2, little);
        }
        sink.integer(big ? 16 : 8, big ? 8 : 4, little);
        sink.integer(entries.size(), big ? 8 : 2, little);
        const std::size_t field_size = big ? 8 : 4;
        for (const Tag& tag : entries)
        {
            sink.integer(tag.id, 2, little);
            sink.integer(tag.type, 2, little);
            sink.integer(tag.count, big ? 8 : 4, little);
            if (tag.data.size() <= field_size)
            {
                sink.write(tag.data);
                for (std::size_t i = tag.data.size(); i < field_size; ++i)
                {
                    sink.integer(0, 1);
                }
            }
            else
            {
                sink.integer(tag.offset, big ? 8 : 4, little);
            }
        }
        sink.integer(0, big ? 8 : 4, little);
        for (const Tag& tag : entries)
        {
            if (tag.data.size() > field_size)
            {
                sink.padTo(tag.offset);
                sink.write(tag.data);
            }
        }
        sink.padTo(pixels);
        for (std::size_t y = 0; y < image.height(); ++y)
        {
            writeSamples(sink, binaryRow(image, y), pixelTypeSize(image.pixelType()), little);
        }
    }
} // namespace placv::detail
