#include "placoordinate/transform/LunarGeoTiffTransform.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace placoordinate
{
    namespace
    {
        constexpr double radiansPerDegree = std::numbers::pi / 180.0;

        void requireFinite(double x, double y)
        {
            if (!std::isfinite(x) || !std::isfinite(y))
            {
                throw std::invalid_argument("Non-finite lunar coordinate");
            }
        }

        void validateLonLat(LunarLonLat lonLat)
        {
            requireFinite(lonLat.longitudeDegrees, lonLat.latitudeDegrees);
            if (std::abs(lonLat.latitudeDegrees) > 90.0)
            {
                throw std::invalid_argument("Lunar latitude must be within [-90, 90] degrees");
            }
        }

        double wrapNear(double longitude, double reference)
        {
            const double difference = std::remainder(longitude, 360.0) - std::remainder(reference, 360.0);
            return reference + std::remainder(difference, 360.0);
        }
    } // namespace

    MapCoordinate LunarGeoTiffTransform::pixelToMap(PixelCoordinate pixel) const
    {
        requireFinite(pixel.column, pixel.row);
        const double column = pixel.column + _pixelCenterOffset;
        const double row = pixel.row + _pixelCenterOffset;
        const auto& m = _rasterMatrix;
        const MapCoordinate result{std::fma(m[0], column, std::fma(m[1], row, _rasterOrigin.x)),
                                   std::fma(m[2], column, std::fma(m[3], row, _rasterOrigin.y))};
        requireFinite(result.x, result.y);
        return result;
    }

    PixelCoordinate LunarGeoTiffTransform::mapToPixel(MapCoordinate map) const
    {
        requireFinite(map.x, map.y);
        const double x = map.x - _rasterOrigin.x;
        const double y = map.y - _rasterOrigin.y;
        const auto& m = _inverseRasterMatrix;
        const PixelCoordinate result{std::fma(m[0], x, m[1] * y) - _pixelCenterOffset,
                                     std::fma(m[2], x, m[3] * y) - _pixelCenterOffset};
        requireFinite(result.column, result.row);
        return result;
    }

    LunarLonLat LunarGeoTiffTransform::mapToLonLat(MapCoordinate map) const
    {
        requireFinite(map.x, map.y);
        const double x = (map.x - _falseOrigin.x) / _projectionScale;
        const double y = (map.y - _falseOrigin.y) / _projectionScale;
        requireFinite(x, y);
        if (_projection == Projection::Equirectangular)
        {
            const double longitude = _centralMeridianDegrees + x / _parallelCosine / radiansPerDegree;
            const double latitude = _latitudeOfOriginDegrees + y / radiansPerDegree;
            requireFinite(longitude, latitude);
            constexpr double poleTolerance = 180.0 * 8.0 * std::numeric_limits<double>::epsilon();
            if (std::abs(latitude) > 90.0 + poleTolerance)
            {
                throw std::invalid_argument("Map coordinate is outside the lunar latitude range");
            }
            return {longitude, std::clamp(latitude, -90.0, 90.0)};
        }

        const double sign = _projection == Projection::NorthPolarStereographic ? 1.0 : -1.0;
        const double rho = std::hypot(x, y);
        const double longitudeOffset = rho == 0.0 ? 0.0 : std::atan2(x, -sign * y) / radiansPerDegree;
        const double polarLatitude = 90.0 - 2.0 * (std::atan(rho) / radiansPerDegree);
        if (!std::isfinite(rho) || polarLatitude <= -90.0)
        {
            throw std::invalid_argument("Map coordinate is outside the representable polar stereographic range");
        }
        return {_centralMeridianDegrees + longitudeOffset, sign * polarLatitude};
    }

    MapCoordinate LunarGeoTiffTransform::lonLatToMap(LunarLonLat lonLat) const
    {
        validateLonLat(lonLat);
        MapCoordinate result;
        if (_projection == Projection::Equirectangular)
        {
            const double longitudeOffset = (lonLat.longitudeDegrees - _centralMeridianDegrees) * radiansPerDegree;
            const double latitudeOffset = (lonLat.latitudeDegrees - _latitudeOfOriginDegrees) * radiansPerDegree;
            result = {std::fma(_projectionScale * _parallelCosine, longitudeOffset, _falseOrigin.x),
                      std::fma(_projectionScale, latitudeOffset, _falseOrigin.y)};
        }
        else
        {
            const double sign = _projection == Projection::NorthPolarStereographic ? 1.0 : -1.0;
            const double polarLatitude = sign * lonLat.latitudeDegrees;
            if (polarLatitude == -90.0)
            {
                throw std::invalid_argument("The opposite pole has no finite polar stereographic coordinate");
            }
            const double longitudeOffset =
                (wrapNear(lonLat.longitudeDegrees, _centralMeridianDegrees) - _centralMeridianDegrees) * radiansPerDegree;
            const double rho = _projectionScale * std::tan((90.0 - polarLatitude) * radiansPerDegree / 2.0);
            result = {std::fma(rho, std::sin(longitudeOffset), _falseOrigin.x),
                      std::fma(-sign * rho, std::cos(longitudeOffset), _falseOrigin.y)};
        }
        requireFinite(result.x, result.y);
        return result;
    }

    LunarBodyFixed LunarGeoTiffTransform::lonLatToBodyFixed(LunarLonLat lonLat, double heightMetres) const
    {
        validateLonLat(lonLat);
        const double radius = _radiusMetres + heightMetres;
        if (!std::isfinite(radius) || radius <= 0.0)
        {
            throw std::invalid_argument("Lunar height must produce a finite, positive radius");
        }
        if (std::abs(lonLat.latitudeDegrees) == 90.0)
        {
            return {0.0, 0.0, std::copysign(radius, lonLat.latitudeDegrees)};
        }
        const double longitude = std::remainder(lonLat.longitudeDegrees, 360.0) * radiansPerDegree;
        const double latitude = lonLat.latitudeDegrees * radiansPerDegree;
        const double equatorialRadius = radius * std::cos(latitude);
        return {equatorialRadius * std::cos(longitude), equatorialRadius * std::sin(longitude),
                radius * std::sin(latitude)};
    }

    LunarLonLatHeight LunarGeoTiffTransform::bodyFixedToLonLat(
        LunarBodyFixed point, std::optional<double> longitudeNearDegrees) const
    {
        requireFinite(point.xMetres, point.yMetres);
        const double reference = longitudeNearDegrees.value_or(_centralMeridianDegrees);
        requireFinite(point.zMetres, reference);
        const double equatorialRadius = std::hypot(point.xMetres, point.yMetres);
        const double radius = std::hypot(equatorialRadius, point.zMetres);
        if (!std::isfinite(radius) || radius == 0.0)
        {
            throw std::invalid_argument("Moon-centered longitude and latitude require a finite, nonzero radius");
        }
        const double longitude = equatorialRadius == 0.0
                                     ? reference
                                     : wrapNear(std::atan2(point.yMetres, point.xMetres) / radiansPerDegree, reference);
        const double latitude = std::atan2(point.zMetres, equatorialRadius) / radiansPerDegree;
        return {{longitude, latitude}, radius - _radiusMetres};
    }
} // namespace placoordinate
