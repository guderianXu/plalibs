#pragma once

#include <cstdint>
#include <vector>

#include "placv/io/image_writer.h"

namespace placv::detail
{
    struct TiffTag
    {
        std::uint16_t id;
        std::uint16_t type;
        std::uint64_t count;
        std::vector<std::uint8_t> data;
        std::uint64_t offset = 0;
    };
    bool hasTiffSpatialMetadata(const ImageMetadata& metadata);
    void validateTiffMetadata(const ImageMetadata& metadata, const ImageInfo& info);
    std::vector<TiffTag> tiffMetadataTags(const ImageMetadata& metadata, bool little);
} // namespace placv::detail
