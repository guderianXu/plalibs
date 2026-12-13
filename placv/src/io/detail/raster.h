#pragma once

#include "file.h"

namespace placv::detail
{
    enum class RasterKind
    {
        Binary,
        AsciiPnm,
        PackedPbm,
        Png,
        Jpeg,
        Tiff
    };
    struct TiffPlan;

    struct Raster
    {
        ImageInfo info;
        ImageMetadata metadata;
        RasterKind kind = RasterKind::Binary;
        RawLayout layout = RawLayout::PixelInterleaved;
        ByteOrder order = ByteOrder::Native;
        std::uint64_t offset = 0;
        std::size_t rowStride = 0;
        std::size_t bandStride = 0;
        std::uint32_t maxSample = 0;
        bool bottomUp = false;
        bool bgr = false;
        bool bitmap = false;
        std::size_t sourcePixelBytes = 0;
        std::vector<std::array<std::uint8_t, 3>> palette;
        std::shared_ptr<TiffPlan> tiff;
    };

    Raster parsePnm(File& file, const ImageReadOptions& options);
    Raster parseBmp(File& file, const ImageReadOptions& options);
    Raster parsePng(File& file, const ImageReadOptions& options);
    Raster parseJpeg(File& file, const ImageReadOptions& options);
    Raster parseTiff(File& file, const ImageReadOptions& options);
    Raster parseRaw(File& file, const RawImageOptions& options);
    void
    readBinary(File& file, const Raster& raster, ImageRegion region, const ImageReadOptions& options, Image& result);
    void
    readPnmText(File& file, const Raster& raster, ImageRegion region, const ImageReadOptions& options, Image& result);
    void readTiff(File& file, const Raster& raster, ImageRegion region, const ImageReadOptions& options, Image& result);
    void readCompressed(File& file, const Raster& raster, const ImageReadOptions& options, Image& result);
    ImageMetadata windowMetadata(const Raster& raster, ImageRegion region);
} // namespace placv::detail
