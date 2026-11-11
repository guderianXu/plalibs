#include <algorithm>
#include <cmath>
#include <set>

#include "placv/core/image_info.h"

namespace placv
{
    void GeoTiffMetadata::validate() const
    {
        if ((!modelPixelScale.empty() && modelPixelScale.size() != 3) || modelTiepoints.size() % 6 != 0 ||
            (!modelTransformation.empty() && modelTransformation.size() != 16) ||
            (!modelPixelScale.empty() && modelTiepoints.empty()) ||
            (!modelPixelScale.empty() && !modelTransformation.empty()) ||
            (!rpcCoefficients.empty() && rpcCoefficients.size() != 92))
        {
            throw ArgumentError("Invalid GeoTIFF scale/tiepoint/transformation tag combination or length");
        }
        for (const std::vector<double>* values :
             {&modelPixelScale, &modelTiepoints, &modelTransformation, &rpcCoefficients})
        {
            for (const double value : *values)
            {
                if (!std::isfinite(value))
                {
                    throw ArgumentError("GeoTIFF coordinate transform must contain finite values");
                }
            }
        }
        if (keyDirectory.empty())
        {
            return;
        }
        if (keyDirectory.size() < 4 || keyDirectory[0] != 1 || keyDirectory[1] != 1 || keyDirectory[2] > 1)
        {
            throw ArgumentError("Unsupported or malformed GeoTIFF key directory header");
        }
        const std::size_t keys = keyDirectory[3];
        if (keys > (keyDirectory.size() - 4) / 4)
        {
            throw ArgumentError("Truncated GeoTIFF key directory entries");
        }
        std::set<std::uint16_t> identifiers;
        for (std::size_t i = 0; i < keys; ++i)
        {
            const std::size_t base = 4 + 4 * i;
            const std::uint16_t id = keyDirectory[base], location = keyDirectory[base + 1];
            const std::size_t count = keyDirectory[base + 2], offset = keyDirectory[base + 3];
            if (!identifiers.insert(id).second || count == 0)
            {
                throw ArgumentError("Duplicate or empty GeoTIFF key entry");
            }
            if (location == 0)
            {
                if (count != 1)
                {
                    throw ArgumentError("Inline GeoTIFF key must contain one SHORT");
                }
                continue;
            }
            std::size_t available = 0;
            switch (location)
            {
            case 34735:
                available = keyDirectory.size();
                break;
            case 34736:
                available = doubleParams.size();
                break;
            case 34737:
                available = asciiParams.size();
                break;
            default:
                throw ArgumentError("Unsupported GeoTIFF key parameter tag reference");
            }
            if (offset > available || count > available - offset)
            {
                throw ArgumentError("GeoTIFF key parameter reference is out of bounds");
            }
        }
    }

    ImageMetadata ImageMetadata::forWindow(ImageRegion region) const
    {
        if (region.width == 0 || region.height == 0)
        {
            throw ArgumentError("Metadata window must be nonempty");
        }
        ImageMetadata result = *this;
        result.attributes["placv.window.x"] = std::to_string(region.x);
        result.attributes["placv.window.y"] = std::to_string(region.y);
        if (!result.geoTiff)
        {
            return result;
        }
        GeoTiffMetadata& geo = *result.geoTiff;
        geo.validate();
        const double x = static_cast<double>(region.x), y = static_cast<double>(region.y);
        if (region.x != 0 || region.y != 0)
        {
            if (!geo.rpcCoefficients.empty())
            {
                geo.rpcCoefficients[2] -= y; // LINE_OFF
                geo.rpcCoefficients[3] -= x; // SAMP_OFF
            }
            for (std::size_t i = 0; i < geo.modelTiepoints.size(); i += 6)
            {
                geo.modelTiepoints[i] -= x;
                geo.modelTiepoints[i + 1] -= y;
            }
            if (!geo.modelTransformation.empty())
            {
                for (std::size_t row = 0; row < 4; ++row)
                {
                    const std::size_t i = row * 4;
                    geo.modelTransformation[i + 3] +=
                        geo.modelTransformation[i] * x + geo.modelTransformation[i + 1] * y;
                }
            }
        }
        geo.validate();
        return result;
    }
} // namespace placv
