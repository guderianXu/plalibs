#pragma once

#include "tiff_directory.h"

namespace placv::detail
{
    std::optional<GeoTiffMetadata> readGeoTiffTags(TiffDirectory& directory);
    void readTiffMetadata(TiffDirectory& directory, ImageMetadata& metadata);
}
