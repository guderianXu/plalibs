#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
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
} // namespace plamatch
