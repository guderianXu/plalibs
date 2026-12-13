#pragma once

#include "decoder.h"

namespace plamatch::detail
{
    struct SampleImage
    {
        std::size_t width = 0, height = 0, channels = 0;
        std::vector<float> values; ///< Normalized unsigned integer samples, gray or RGB; no 8-bit intermediate.
    };

    inline std::size_t
    sampleStorage(std::size_t width, std::size_t height, std::size_t channels, const DecodeOptions& options)
    {
        checkImageSize(width, height, options);
        const auto pixels = checkedProduct(width, height);
        const auto storage = checkedProduct(checkedProduct(pixels, channels), sizeof(float));
        const auto converted = checkedProduct(pixels, sizeof(float));
        if (storage > options.maxWorkingBytes || converted > options.maxWorkingBytes - storage)
        {
            throw std::runtime_error("sample/preview buffers exceed maxWorkingBytes");
        }
        return storage + converted;
    }

    SampleImage decodeTiff(std::span<const std::uint8_t> bytes, const DecodeOptions& options);
    SampleImage decodePnm(std::span<const std::uint8_t> bytes, const DecodeOptions& options);
    Image samplesToRgb(const SampleImage& image);
    GrayImage samplesToGray(SampleImage image);
} // namespace plamatch::detail
