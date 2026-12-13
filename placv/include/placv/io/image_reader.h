#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "placv/core/size.h"

#include "placv/core/image.h"

namespace placv
{
    enum class ByteOrder
    {
        Native,
        LittleEndian,
        BigEndian
    };
    enum class RawLayout
    {
        PixelInterleaved,
        BandSequential,
        LineInterleaved
    };

    /// File errors include the source path and a machine-readable category.
    class ImageReadError : public IoError
    {
    public:
        using IoError::IoError;
    };

    /// RAW describes uncompressed scalar samples; packed 10/12-bit data is not supported.
    struct RawImageOptions
    {
        ImageInfo info;
        ByteOrder byteOrder = ByteOrder::Native;
        RawLayout layout = RawLayout::PixelInterleaved;
        std::uint64_t dataOffset = 0;
        /// Zero selects tightly packed rows/bands. Units are bytes, not samples.
        std::size_t rowStrideBytes = 0;
        std::size_t bandStrideBytes = 0;
        ImageMetadata metadata;
    };

    struct ImageReadOptions
    {
        /// Limit the returned image allocation; window reads are checked against their output size.
        std::size_t maxDecodedBytes = 512ULL * 1024 * 1024;
        /// Bound textual header scans and individual tokens (also capped at 256 characters).
        std::size_t maxHeaderBytes = 1024 * 1024;
        /// Limit encoded buffers and total codec scratch respectively. TIFF/RAW stay seek-based.
        std::size_t maxInputBytes = 512ULL * 1024 * 1024;
        std::size_t maxWorkingBytes = 1024ULL * 1024 * 1024;
        /// Explicit RAW overrides signature detection; no extension-based guessing.
        std::optional<RawImageOptions> raw;
        /// Zero is the base image. Positive indices address readTiffOverviews() entries starting at 1.
        std::size_t tiffOverview = 0;
    };

    /// Reduced TIFF directories, largest first. Does not decode or validate compressed pixels.
    std::vector<Size> readTiffOverviews(const std::filesystem::path& path, std::size_t maxHeaderBytes = 1024 * 1024);

    /// Reads the first image in a file. Opening parses metadata without allocating image pixels.
    /// CPU-only, synchronous. A reader is not safe for concurrent calls; use separate readers.
    class ImageReader
    {
    public:
        explicit ImageReader(const std::filesystem::path& path, ImageReadOptions options = {});
        ~ImageReader();
        ImageReader(ImageReader&&) noexcept;
        ImageReader& operator=(ImageReader&&) noexcept;
        ImageReader(const ImageReader&) = delete;
        ImageReader& operator=(const ImageReader&) = delete;

        /// References remain valid until the reader is destroyed or move-assigned.
        const ImageInfo& info() const;
        const ImageMetadata& metadata() const;
        Image read();
        /// Reuse matching pixel storage, otherwise replace it after successful decode.
        /// Preflight errors preserve destination. Once decoding starts, a reused buffer may
        /// be partially written on failure; its metadata is then cleared. Success installs
        /// the current file/window metadata. Codec/block work buffers may still allocate.
        void read(Image& destination);
        /// RAW/PNM/BMP and TIFF read windows directly; PNG/JPEG decode the full image first.
        /// PNG/JPEG full-image allocation must also fit maxDecodedBytes; ASCII PNM scans samples.
        /// Returned metadata records window origin in placv.window.x/y attributes.
        Image readWindow(ImageRegion region);
        void readWindow(Image& destination, ImageRegion region);

    private:
        class Impl;
        std::unique_ptr<Impl> _impl;
    };

    /// Reads owned georeferencing and RPC tag values from the first TIFF/BigTIFF directory.
    /// Returns nullopt if none are present. The budget covers the directory and requested tags.
    /// Pixel codecs, strip/tile tables and pixel data are outside this operation.
    /// A zero budget throws ArgumentError. File, format, and budget failures throw ImageReadError.
    std::optional<GeoTiffMetadata> readGeoTiffMetadata(const std::filesystem::path& path,
                                                      std::size_t maxHeaderBytes = 1024 * 1024);

    ImageInfo readImageInfo(const std::filesystem::path& path, ImageReadOptions options = {});
    Image readImage(const std::filesystem::path& path, ImageReadOptions options = {});
    void readImage(const std::filesystem::path& path, Image& destination, ImageReadOptions options = {});
    Image readImageWindow(const std::filesystem::path& path, ImageRegion region, ImageReadOptions options = {});
    void readImageWindow(const std::filesystem::path& path,
                         Image& destination,
                         ImageRegion region,
                         ImageReadOptions options = {});
} // namespace placv
