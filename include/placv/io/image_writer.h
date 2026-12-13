#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>

#include "placv/io/image_reader.h"

namespace placv
{
    enum class ImageFormat
    {
        FromExtension,
        Png,
        Jpeg,
        Tiff,
        Bmp,
        Pnm,
        Pfm,
        Raw
    };

    class ImageWriteError : public IoError
    {
    public:
        using IoError::IoError;
    };
    struct ImageWriteOptions
    {
        ImageFormat format = ImageFormat::FromExtension;
        ByteOrder byteOrder = ByteOrder::Native; // RAW, PFM and TIFF.
        RawLayout rawLayout = RawLayout::PixelInterleaved;
        int jpegQuality = 90;      // 1..100; baseline 4:4:4 JPEG, no alpha.
        bool forceBigTiff = false; // Otherwise select BigTIFF automatically when classic offsets do not fit.
        /// Override the owning Image metadata, or supply metadata for a view.
        std::optional<ImageMetadata> metadata;
        /// False explicitly requests pixel-only output. Default rejects formats that cannot retain georeferencing.
        bool preserveMetadata = true;
    };
    // Synchronous writing, including strided ROIs. Views carry no metadata: supply
    // options.metadata when needed. No implicit type/color conversion. Validation occurs
    // before opening the output. Existing files are overwritten; write failure may leave
    // a partial file and always throws a path-bearing ImageWriteError.
    void writeImage(const std::filesystem::path& path, ConstImageView image, ImageWriteOptions options = {});
    /// Preserve GeoTIFF/GDAL metadata by default, without copying image pixels.
    void writeImage(const std::filesystem::path& path, const Image& image, ImageWriteOptions options = {});

    struct TiffPyramidOptions
    {
        std::size_t maxLastEdge = 256;
        ImageReadOptions readOptions;
        /// Synchronous, monotone fraction in [0, 1]. Return false to cancel and discard the cache.
        std::function<bool(double)> progress;
    };

    /// Build a separate tiled BigTIFF cache from a TIFF, starting at half resolution.
    /// Never replace the source or an existing destination. False means cancelled.
    bool buildTiffPyramid(const std::filesystem::path& source, const std::filesystem::path& destination,
                          const TiffPyramidOptions& options = {});
} // namespace placv
