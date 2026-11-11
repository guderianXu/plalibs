#pragma once

#include "detail.h"

namespace placv::detail
{
    inline ImageInfo maskInfo(ConstImageView source)
    {
        return {source.width(), source.height(), 1, PixelType::UInt8, ColorModel::Gray};
    }

    inline void validateMask(ConstImageView source, ConstImageView mask)
    {
        validate(mask);
        const ImageInfo& info = mask.info();
        if (info.width != source.width() || info.height != source.height() || info.bands != 1 ||
            info.pixelType != PixelType::UInt8)
        {
            throw ArgumentError("Mask must be equally sized single-band UInt8 (zero/nonzero)");
        }
    }
} // namespace placv::detail
