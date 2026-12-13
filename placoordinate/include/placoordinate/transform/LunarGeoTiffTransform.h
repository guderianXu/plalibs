#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace placoordinate
{
    struct GeoTiffTagView
    {
        std::span<const double> modelPixelScale;
        std::span<const double> modelTiepoints;
        std::span<const double> modelTransformation;
        std::span<const std::uint16_t> keyDirectory;
        std::span<const double> doubleParams;
        std::string_view asciiParams;
    };

    /// Zero-based coordinates with integers at pixel centers or point samples.
    struct PixelCoordinate
    {
        double column;
        double row;
    };

    /// Projected easting and northing in the GeoTIFF's native linear units.
    struct MapCoordinate
    {
        double x;
        double y;
    };

    /// East-positive longitude and north-positive latitude on the source sphere.
    struct LunarLonLat
    {
        double longitudeDegrees;
        double latitudeDegrees;
    };

    struct LunarLonLatHeight
    {
        LunarLonLat lonLat;
        double heightMetres;
    };

    /// Moon-centered XYZ in the source lunar frame. +X crosses the reference meridian.
    struct LunarBodyFixed
    {
        double xMetres;
        double yMetres;
        double zMetres;
    };

    /// Transforms an affine, map-projected, spherical lunar GeoTIFF.
    /// The caller identifies the product as lunar and supplies heights above its reference sphere.
    /// Invalid, ambiguous and unsupported inputs throw std::invalid_argument.
    class LunarGeoTiffTransform
    {
    public:
        /// Reads explicit GeoKeys. The returned transform does not borrow from the tags.
        static LunarGeoTiffTransform fromGeoTiff(GeoTiffTagView tags);

        /// Accepts placv::GeoTiffMetadata directly without a placv dependency.
        template <typename Metadata>
        static LunarGeoTiffTransform fromGeoTiff(const Metadata& metadata)
        {
            return fromGeoTiff(GeoTiffTagView{metadata.modelPixelScale,
                                            metadata.modelTiepoints,
                                            metadata.modelTransformation,
                                            metadata.keyDirectory,
                                            metadata.doubleParams,
                                            metadata.asciiParams});
        }

        MapCoordinate pixelToMap(PixelCoordinate pixel) const;
        PixelCoordinate mapToPixel(MapCoordinate map) const;

        /// Equirectangular longitude keeps the map's full range instead of wrapping at 180 degrees.
        LunarLonLat mapToLonLat(MapCoordinate map) const;
        MapCoordinate lonLatToMap(LunarLonLat lonLat) const;

        LunarBodyFixed lonLatToBodyFixed(LunarLonLat lonLat, double heightMetres) const;
        /// Returns the longitude branch nearest the given longitude, defaulting to the central meridian.
        LunarLonLatHeight bodyFixedToLonLat(
            LunarBodyFixed point, std::optional<double> longitudeNearDegrees = std::nullopt) const;

    private:
        LunarGeoTiffTransform() = default;
        void readRasterMapping(GeoTiffTagView tags);

        enum class Projection
        {
            Equirectangular,
            NorthPolarStereographic,
            SouthPolarStereographic,
        };

        Projection _projection = Projection::Equirectangular;
        double _radiusMetres = 0.0;
        double _centralMeridianDegrees = 0.0;
        double _latitudeOfOriginDegrees = 0.0;
        double _projectionScale = 0.0; // Map units per radian for EQC, radial coefficient for polar stereographic.
        double _parallelCosine = 1.0;
        MapCoordinate _falseOrigin{};
        std::array<double, 4> _rasterMatrix{};
        std::array<double, 4> _inverseRasterMatrix{};
        MapCoordinate _rasterOrigin{};
        double _pixelCenterOffset = 0.0;
    };
} // namespace placoordinate
