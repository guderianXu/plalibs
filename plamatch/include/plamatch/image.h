#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <stop_token>
#include <vector>

namespace plamatch
{
    struct DecodeOptions
    {
        std::size_t maxPixels = 100'000'000;
        std::size_t maxInputBytes = 512 * 1024 * 1024;
        std::size_t maxWorkingBytes = 1024 * 1024 * 1024;
    };

    /// RGB8 in file raster order. Alpha is discarded, without compositing or colour-profile conversion.
    struct Image
    {
        std::size_t width = 0;
        std::size_t height = 0;
        std::vector<std::uint8_t> rgb;
        void validate() const;
    };

    /// Row-major, finite normalized samples in [0,1]. Pixel centres use integer coordinates.
    struct GrayImage
    {
        std::size_t width = 0;
        std::size_t height = 0;
        std::vector<float> gray;
        float& at(std::size_t x, std::size_t y)
        {
            return gray[y * width + x];
        }
        float at(std::size_t x, std::size_t y) const
        {
            return gray[y * width + x];
        }
        void validate() const;
    };

    /// Throws std::runtime_error for malformed/unsupported formats and exceeded decode limits.
    Image decodeImage(std::span<const std::uint8_t> encoded, const DecodeOptions& options = {});
    Image loadImage(const std::filesystem::path& path, const DecodeOptions& options = {});
    GrayImage toGray(const Image& image);
    /// TIFF/PNM integer samples are normalized directly to float, preserving 16-bit intensity steps.
    GrayImage decodeGrayImage(std::span<const std::uint8_t> encoded, const DecodeOptions& options = {});
    GrayImage loadGrayImage(const std::filesystem::path& path, const DecodeOptions& options = {});

    struct ImageBatchOptions
    {
        /// Maximum simultaneous files including callbacks. Zero selects up to 8 hardware threads.
        std::size_t workers = 0;
        DecodeOptions decode; ///< Per file. Ordered loads retain all returned images.
        std::stop_token cancellation;
    };

    /// Preserve input order, including repeated paths. No partial vector is returned on failure.
    std::vector<Image> loadImages(std::span<const std::filesystem::path> paths, const ImageBatchOptions& options = {});
    std::vector<GrayImage> loadGrayImages(std::span<const std::filesystem::path> paths,
                                          const ImageBatchOptions& options = {});

    /// A worker passes each decoded image to consume(inputIndex, image) before taking another file.
    /// Calls may overlap and arrive out of order. Use workers=1 for a serial consumer.
    /// Move the image into owned storage to keep it after the callback returns. Otherwise the
    /// worker may reuse its pixel buffer for a subsequent file.
    /// Cancellation is checked between files and before callbacks. All workers finish before return
    /// or exception propagation. Completed callbacks are not rolled back.
    void forEachGrayImage(std::span<const std::filesystem::path> paths,
                          const std::function<void(std::size_t, GrayImage&&)>& consume,
                          const ImageBatchOptions& options = {});
} // namespace plamatch
