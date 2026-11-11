#pragma once

#include "tiff_directory.h"

namespace placv::detail
{
    void readTiffMetadata(TiffDirectory& directory, ImageMetadata& metadata);
}
