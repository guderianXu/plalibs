#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "placv/error.h"

namespace placv
{
    static_assert(sizeof(float) == 4 && sizeof(double) == 8 && std::numeric_limits<float>::is_iec559 &&
                      std::numeric_limits<double>::is_iec559,
                  "PlaCV requires IEEE-754 binary32/binary64 scalars");
    enum class PixelType
    {
        UInt8,
        Int8,
        UInt16,
        Int16,
        UInt32,
        Int32,
        Float32,
        Float64
    };

    enum class ColorModel
    {
        Unspecified,
        Gray,
        GrayAlpha,
        RGB,
        RGBA
    };

    /// Logical coordinates use an upper-left origin; x is column and y is row.
    struct ImageRegion
    {
        std::size_t x = 0;
        std::size_t y = 0;
        std::size_t width = 0;
        std::size_t height = 0;
    };

    /// In-memory samples are native-endian, row-major and pixel-interleaved (HWC).
    struct ImageInfo
    {
        std::size_t width = 0;
        std::size_t height = 0;
        std::size_t bands = 0;
        PixelType pixelType = PixelType::UInt8;
        ColorModel colorModel = ColorModel::Unspecified;

        bool operator==(const ImageInfo&) const = default;

        /// Reject zero dimensions, inconsistent color models and size overflow.
        void validate() const;
        std::size_t sampleCount() const;
        std::size_t rowBytes() const;
        std::size_t byteCount() const;
    };

    /// Calibration is descriptive: readers do not apply scale/offset or replace NoData.
    struct BandMetadata
    {
        std::string name;
        std::string unit;
        std::optional<double> noData;
        double scale = 1.0;
        double offset = 0.0;
    };

    /// Lossless GeoTIFF tag values; no EPSG lookup, reprojection or axis normalization.
    /// Empty vectors/strings mean absent tags. ASCII retains its original delimiters/NUL.
    struct GeoTiffMetadata
    {
        std::vector<double> modelPixelScale;     // Tag 33550: three doubles.
        std::vector<double> modelTiepoints;      // Tag 33922: groups of I,J,K,X,Y,Z.
        std::vector<double> modelTransformation; // Tag 34264: row-major 4x4 raster-to-model matrix.
        std::vector<std::uint16_t> keyDirectory; // Tag 34735, including header and referenced SHORT values.
        std::vector<double> doubleParams;        // Tag 34736.
        std::string asciiParams;                 // Tag 34737.
        std::vector<double> rpcCoefficients;     // TIFF tag 50844: 92 doubles in RPC00B order.

        /// Reject malformed tag lengths, nonfinite transforms and invalid GeoKey references.
        void validate() const;
    };

    struct ImageMetadata
    {
        std::filesystem::path sourcePath;
        std::string format;
        /// Empty means unspecified; otherwise one entry per image band.
        std::vector<BandMetadata> bands;
        std::map<std::string, std::string> attributes;
        std::optional<GeoTiffMetadata> geoTiff;

        /// Copy metadata for a cropped raster; shift raster coordinates, retain CRS/PixelIsPoint.
        /// Region coordinates are relative to this metadata's image; bounds need caller validation.
        ImageMetadata forWindow(ImageRegion region) const;
    };

    std::size_t pixelTypeSize(PixelType type);
    const char* pixelTypeName(PixelType type);

    template <typename T> constexpr PixelType pixelTypeOf()
    {
        using Value = std::remove_cv_t<T>;
        if constexpr (std::is_same_v<Value, std::uint8_t>)
        {
            return PixelType::UInt8;
        }
        else if constexpr (std::is_same_v<Value, std::int8_t>)
        {
            return PixelType::Int8;
        }
        else if constexpr (std::is_same_v<Value, std::uint16_t>)
        {
            return PixelType::UInt16;
        }
        else if constexpr (std::is_same_v<Value, std::int16_t>)
        {
            return PixelType::Int16;
        }
        else if constexpr (std::is_same_v<Value, std::uint32_t>)
        {
            return PixelType::UInt32;
        }
        else if constexpr (std::is_same_v<Value, std::int32_t>)
        {
            return PixelType::Int32;
        }
        else if constexpr (std::is_same_v<Value, float>)
        {
            return PixelType::Float32;
        }
        else if constexpr (std::is_same_v<Value, double>)
        {
            return PixelType::Float64;
        }
        else
        {
            static_assert(!std::is_same_v<Value, Value>, "Unsupported PlaCV pixel type");
        }
    }
} // namespace placv
