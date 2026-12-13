#include "placoordinate/transform/LunarGeoTiffTransform.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>

namespace placoordinate
{
    namespace
    {
        constexpr double radiansPerDegree = std::numbers::pi / 180.0;
        constexpr std::uint16_t userDefined = 32767;

        enum class Key : std::uint16_t
        {
            ModelType = 1024,
            RasterType = 1025,
            GeodeticCrs = 2048,
            Datum = 2050,
            PrimeMeridian = 2051,
            GeodeticUnits = 2052,
            GeodeticUnitSize = 2053,
            AngularUnits = 2054,
            AngularUnitSize = 2055,
            Ellipsoid = 2056,
            SemiMajor = 2057,
            SemiMinor = 2058,
            InverseFlattening = 2059,
            PrimeMeridianLongitude = 2061,
            ProjectedCrs = 3072,
            Projection = 3074,
            Method = 3075,
            ProjectedUnits = 3076,
            ProjectedUnitSize = 3077,
            StandardParallel = 3078,
            OriginLongitude = 3080,
            OriginLatitude = 3081,
            FalseEasting = 3082,
            FalseNorthing = 3083,
            FalseOriginLongitude = 3084,
            FalseOriginLatitude = 3085,
            FalseOriginEasting = 3086,
            FalseOriginNorthing = 3087,
            CenterLongitude = 3088,
            CenterLatitude = 3089,
            CenterEasting = 3090,
            CenterNorthing = 3091,
            ScaleAtOrigin = 3092,
            ScaleAtCenter = 3093,
            PoleLongitude = 3095,
        };

        bool nearlyEqual(double a, double b)
        {
            constexpr double tolerance = 64.0 * std::numeric_limits<double>::epsilon();
            return std::isfinite(a) && std::isfinite(b) &&
                   std::abs(a - b) <= tolerance * std::max(std::abs(a), std::abs(b));
        }

        class GeoKeys
        {
        public:
            explicit GeoKeys(GeoTiffTagView tags) : _doubles(tags.doubleParams)
            {
                const auto directory = tags.keyDirectory;
                if (directory.size() < 4 || directory[0] != 1 || directory[1] != 1 || directory[2] > 1 ||
                    directory[3] > (directory.size() - 4) / 4)
                {
                    throw std::invalid_argument("Missing, unsupported or truncated GeoTIFF key directory");
                }
                for (std::size_t i = 0; i < directory[3]; ++i)
                {
                    const auto record = directory.subspan(4 + 4 * i, 4);
                    const Entry entry{record[1], record[2], record[3]};
                    validateEntry(entry, tags);
                    if (!_entries.emplace(static_cast<Key>(record[0]), entry).second)
                    {
                        throw std::invalid_argument("Duplicate GeoTIFF key " + std::to_string(record[0]));
                    }
                }
            }

            std::optional<std::uint16_t> shortValue(Key key) const
            {
                const auto entry = _entries.find(key);
                if (entry == _entries.end())
                {
                    return std::nullopt;
                }
                if (entry->second.location != 0)
                {
                    throw std::invalid_argument("GeoTIFF key " + keyId(key) + " must be an inline SHORT");
                }
                return entry->second.offset;
            }

            std::optional<double> doubleValue(Key key) const
            {
                const auto entry = _entries.find(key);
                if (entry == _entries.end())
                {
                    return std::nullopt;
                }
                if (entry->second.location != 34736 || entry->second.count != 1 ||
                    !std::isfinite(_doubles[entry->second.offset]))
                {
                    throw std::invalid_argument("GeoTIFF key " + keyId(key) + " must be a finite DOUBLE");
                }
                return _doubles[entry->second.offset];
            }

            std::optional<double> doubleValue(std::initializer_list<Key> aliases) const
            {
                std::optional<double> result;
                for (const Key key : aliases)
                {
                    const auto value = doubleValue(key);
                    if (value)
                    {
                        if (result && !nearlyEqual(*result, *value))
                        {
                            throw std::invalid_argument("Conflicting GeoTIFF projection parameters at key " + keyId(key));
                        }
                        result = value;
                    }
                }
                return result;
            }

        private:
            struct Entry
            {
                std::uint16_t location;
                std::uint16_t count;
                std::uint16_t offset;
            };

            static std::string keyId(Key key)
            {
                return std::to_string(static_cast<std::uint16_t>(key));
            }

            static void validateEntry(Entry entry, GeoTiffTagView tags)
            {
                if (entry.location == 0 && entry.count == 1)
                {
                    return;
                }
                std::size_t size = 0;
                switch (entry.location)
                {
                case 34735:
                    size = tags.keyDirectory.size();
                    break;
                case 34736:
                    size = tags.doubleParams.size();
                    break;
                case 34737:
                    size = tags.asciiParams.size();
                    break;
                default:
                    throw std::invalid_argument("Unsupported GeoTIFF key storage or invalid inline key");
                }
                if (entry.count == 0 || entry.offset > size || entry.count > size - entry.offset)
                {
                    throw std::invalid_argument("Invalid GeoTIFF key value range");
                }
            }

            std::span<const double> _doubles;
            std::map<Key, Entry> _entries;
        };

        double unitSize(const GeoKeys& keys, Key codeKey, Key sizeKey, std::uint16_t defaultCode, double defaultSize)
        {
            const auto code = keys.shortValue(codeKey);
            const auto size = keys.doubleValue(sizeKey);
            if (code == defaultCode && (!size || nearlyEqual(*size, defaultSize)))
            {
                return defaultSize;
            }
            if (codeKey == Key::AngularUnits && code == 9101 && (!size || nearlyEqual(*size, 1.0)))
            {
                return 1.0;
            }
            if ((!code || code == userDefined) && size && *size > 0.0)
            {
                return *size;
            }
            if (!code && !size)
            {
                return defaultSize;
            }
            throw std::invalid_argument("Unsupported or conflicting GeoTIFF unit definition");
        }

        double latitudeInDegrees(double value, double degreesPerUnit)
        {
            constexpr double poleTolerance = 180.0 * 8.0 * std::numeric_limits<double>::epsilon();
            const double latitude = value * degreesPerUnit;
            if (!std::isfinite(latitude) || std::abs(latitude) > 90.0 + poleTolerance)
            {
                throw std::invalid_argument("Invalid latitude in GeoTIFF projection");
            }
            return std::abs(std::abs(latitude) - 90.0) <= poleTolerance
                       ? std::copysign(90.0, latitude)
                       : latitude;
        }

        void requireFiniteTag(std::span<const double> values)
        {
            if (!std::ranges::all_of(values, [](double value) { return std::isfinite(value); }))
            {
                throw std::invalid_argument("GeoTIFF raster transform contains non-finite values");
            }
        }
    } // namespace

    LunarGeoTiffTransform LunarGeoTiffTransform::fromGeoTiff(GeoTiffTagView tags)
    {
        const GeoKeys keys(tags);
        if (keys.shortValue(Key::ModelType) != 1)
        {
            throw std::invalid_argument("Lunar GeoTIFF requires a projected CRS");
        }
        for (const Key key : {Key::ProjectedCrs, Key::Projection, Key::GeodeticCrs, Key::Datum, Key::Ellipsoid})
        {
            if (keys.shortValue(key).value_or(userDefined) != userDefined)
            {
                throw std::invalid_argument("Lunar GeoTIFF requires explicit CRS and projection parameters");
            }
        }

        const auto primeMeridian = keys.shortValue(Key::PrimeMeridian).value_or(userDefined);
        if ((primeMeridian != userDefined && primeMeridian != 8901) ||
            keys.doubleValue(Key::PrimeMeridianLongitude).value_or(0.0) != 0.0)
        {
            throw std::invalid_argument("Lunar GeoTIFF requires a zero-offset reference meridian");
        }

        const auto semiMinor = keys.doubleValue(Key::SemiMinor);
        const auto inverseFlattening = keys.doubleValue(Key::InverseFlattening);
        const double semiMajor = keys.doubleValue(Key::SemiMajor).value_or(0.0);
        if (semiMajor <= 0.0 || (!semiMinor && !inverseFlattening) ||
            (semiMinor && !nearlyEqual(*semiMinor, semiMajor)) ||
            (inverseFlattening && *inverseFlattening != 0.0))
        {
            throw std::invalid_argument("Lunar GeoTIFF requires an explicitly defined spherical reference body");
        }

        LunarGeoTiffTransform result;
        const double degreesPerUnit = unitSize(keys, Key::AngularUnits, Key::AngularUnitSize, 9102, radiansPerDegree) /
                                      radiansPerDegree;
        const double metresPerMapUnit = unitSize(keys, Key::ProjectedUnits, Key::ProjectedUnitSize, 9001, 1.0);
        result._radiusMetres = semiMajor * unitSize(keys, Key::GeodeticUnits, Key::GeodeticUnitSize, 9001, 1.0);
        result._projectionScale = result._radiusMetres / metresPerMapUnit;
        result._falseOrigin = {
            keys.doubleValue({Key::FalseEasting, Key::FalseOriginEasting, Key::CenterEasting}).value_or(0.0),
            keys.doubleValue({Key::FalseNorthing, Key::FalseOriginNorthing, Key::CenterNorthing}).value_or(0.0)};

        const auto originLatitude =
            keys.doubleValue({Key::OriginLatitude, Key::CenterLatitude, Key::FalseOriginLatitude});
        const auto standardParallel = keys.doubleValue(Key::StandardParallel);
        const double originDegrees = latitudeInDegrees(originLatitude.value_or(0.0), degreesPerUnit);
        double standardDegrees = latitudeInDegrees(standardParallel.value_or(0.0), degreesPerUnit);
        const auto method = keys.shortValue(Key::Method);
        if (method == 17) // CT_Equirectangular
        {
            result._centralMeridianDegrees =
                keys.doubleValue({Key::OriginLongitude, Key::CenterLongitude, Key::FalseOriginLongitude})
                    .value_or(0.0) * degreesPerUnit;
            if (std::abs(standardDegrees) == 90.0)
            {
                throw std::invalid_argument("Equirectangular standard parallel cannot be at a pole");
            }
            result._latitudeOfOriginDegrees = originDegrees;
            result._parallelCosine = std::cos(standardDegrees * radiansPerDegree);
        }
        else if (method == 15) // CT_PolarStereographic
        {
            result._centralMeridianDegrees =
                keys.doubleValue({Key::PoleLongitude, Key::OriginLongitude, Key::CenterLongitude,
                                  Key::FalseOriginLongitude}).value_or(0.0) * degreesPerUnit;
            if (keys.doubleValue(Key::FalseOriginLatitude) && std::abs(originDegrees) != 90.0)
            {
                throw std::invalid_argument("Polar stereographic with a false origin away from the pole is unsupported");
            }
            const double hemisphere = originLatitude ? originDegrees : standardDegrees;
            if (hemisphere == 0.0)
            {
                throw std::invalid_argument("Polar stereographic GeoTIFF needs an explicit hemisphere");
            }
            const double sign = std::copysign(1.0, hemisphere);
            result._projection = sign > 0.0 ? Projection::NorthPolarStereographic : Projection::SouthPolarStereographic;

            // Some writers put the latitude of true scale in ProjNatOriginLatGeoKey.
            const bool legacyParallel = originLatitude && std::abs(originDegrees) < 90.0;
            if (legacyParallel)
            {
                if (standardParallel && !nearlyEqual(standardDegrees, originDegrees))
                {
                    throw std::invalid_argument("Conflicting polar stereographic standard parallels");
                }
                standardDegrees = originDegrees;
            }
            const auto scale = keys.doubleValue({Key::ScaleAtOrigin, Key::ScaleAtCenter});
            double poleScale = scale.value_or(1.0);
            if (legacyParallel || standardParallel)
            {
                if (standardDegrees * sign < 0.0)
                {
                    throw std::invalid_argument("Invalid polar stereographic standard parallel");
                }
                if (std::abs(standardDegrees) < 90.0)
                {
                    poleScale = (1.0 + std::sin(sign * standardDegrees * radiansPerDegree)) / 2.0;
                    if (scale && *scale != 1.0 && !nearlyEqual(*scale, poleScale))
                    {
                        throw std::invalid_argument("Conflicting polar stereographic scale and standard parallel");
                    }
                }
            }
            result._projectionScale *= 2.0 * poleScale;
        }
        else
        {
            throw std::invalid_argument("Unsupported lunar GeoTIFF projection method");
        }

        if (!std::isfinite(result._radiusMetres) || result._radiusMetres <= 0.0 ||
            !std::isfinite(result._centralMeridianDegrees) ||
            !std::isfinite(result._projectionScale) || result._projectionScale <= 0.0)
        {
            throw std::invalid_argument("Invalid lunar GeoTIFF radius or projection scale");
        }

        const auto rasterType = keys.shortValue(Key::RasterType).value_or(1);
        if (rasterType != 1 && rasterType != 2)
        {
            throw std::invalid_argument("Unsupported GeoTIFF raster type");
        }
        result._pixelCenterOffset = rasterType == 1 ? 0.5 : 0.0;

        result.readRasterMapping(tags);
        return result;
    }

    void LunarGeoTiffTransform::readRasterMapping(GeoTiffTagView tags)
    {
        const auto matrix = tags.modelTransformation;
        const auto scale = tags.modelPixelScale;
        const auto ties = tags.modelTiepoints;
        requireFiniteTag(matrix);
        requireFiniteTag(scale);
        requireFiniteTag(ties);
        if (!matrix.empty())
        {
            if (matrix.size() != 16 || !scale.empty() ||
                matrix[12] != 0.0 || matrix[13] != 0.0 || matrix[14] != 0.0 || matrix[15] != 1.0)
            {
                throw std::invalid_argument("Lunar GeoTIFF requires an affine raster-to-map matrix");
            }
            _rasterMatrix = {matrix[0], matrix[1], matrix[4], matrix[5]};
            _rasterOrigin = {matrix[3], matrix[7]};
        }
        else
        {
            if (scale.size() != 3 || ties.empty() || ties.size() % 6 != 0)
            {
                throw std::invalid_argument("Lunar GeoTIFF requires a raster scale and tie point or an affine matrix");
            }
            _rasterMatrix = {scale[0], 0.0, 0.0, -scale[1]};
            _rasterOrigin = {std::fma(-scale[0], ties[0], ties[3]),
                                    std::fma(scale[1], ties[1], ties[4])};
            for (std::size_t i = 6; i < ties.size(); i += 6)
            {
                const double x = std::fma(scale[0], ties[i] - ties[0], ties[3]);
                const double y = std::fma(-scale[1], ties[i + 1] - ties[1], ties[4]);
                if ((!nearlyEqual(x, ties[i + 3]) && std::abs(x - ties[i + 3]) > 1e-8) ||
                    (!nearlyEqual(y, ties[i + 4]) && std::abs(y - ties[i + 4]) > 1e-8))
                {
                    throw std::invalid_argument("GeoTIFF tie points disagree with the raster scale");
                }
            }
        }

        const auto& m = _rasterMatrix;
        // Scale the determinant to avoid overflow or underflow from the raster units.
        const double norm = std::max({std::abs(m[0]), std::abs(m[1]), std::abs(m[2]), std::abs(m[3])});
        if (norm == 0.0 || !std::isfinite(_rasterOrigin.x) || !std::isfinite(_rasterOrigin.y))
        {
            throw std::invalid_argument("Invalid GeoTIFF affine raster transform");
        }
        const double a = m[0] / norm, b = m[1] / norm, c = m[2] / norm, d = m[3] / norm;
        const double determinant = a * d - b * c;
        if (std::abs(determinant) <= std::numeric_limits<double>::epsilon())
        {
            throw std::invalid_argument("GeoTIFF affine raster transform is singular");
        }
        _inverseRasterMatrix = {(d / determinant) / norm, (-b / determinant) / norm,
                                       (-c / determinant) / norm, (a / determinant) / norm};
        requireFiniteTag(_inverseRasterMatrix);
    }
} // namespace placoordinate
