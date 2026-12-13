#include <string>

#include "tiff_metadata.h"

namespace placv::detail
{
    namespace
    {
        std::string ascii(TiffDirectory& directory, unsigned tag)
        {
            if (directory.fieldType(tag) != 2)
            {
                throw ArgumentError("TIFF text metadata tag must have ASCII type");
            }
            const std::vector<std::uint8_t> bytes = directory.payload(tag);
            return {bytes.begin(), bytes.end()};
        }
    } // namespace
    std::optional<GeoTiffMetadata> readGeoTiffTags(TiffDirectory& directory)
    {
        GeoTiffMetadata geo;
        bool present = false;
        for (const unsigned tag : {33550U, 33922U, 34264U, 34736U, 50844U})
        {
            if (!directory.has(tag))
            {
                continue;
            }
            present = true;
            std::vector<double> data = directory.doubles(tag);
            switch (tag)
            {
            case 33550:
                geo.modelPixelScale = std::move(data);
                break;
            case 33922:
                geo.modelTiepoints = std::move(data);
                break;
            case 34264:
                geo.modelTransformation = std::move(data);
                break;
            case 34736:
                geo.doubleParams = std::move(data);
                break;
            case 50844:
                geo.rpcCoefficients = std::move(data);
                break;
            }
        }
        if (directory.has(34735))
        {
            if (directory.fieldType(34735) != 3)
            {
                throw ArgumentError("GeoTIFF key directory must have SHORT type");
            }
            present = true;
            const std::vector<std::uint64_t> values = directory.values(34735);
            if (values.empty())
            {
                throw ArgumentError("GeoTIFF key directory must not be empty");
            }
            geo.keyDirectory.reserve(values.size());
            for (const std::uint64_t value : values)
            {
                geo.keyDirectory.push_back(static_cast<std::uint16_t>(value));
            }
        }
        if (directory.has(34737))
        {
            present = true;
            geo.asciiParams = ascii(directory, 34737);
        }
        if (!present)
        {
            return std::nullopt;
        }
        geo.validate();
        return geo;
    }

    void readTiffMetadata(TiffDirectory& directory, ImageMetadata& metadata)
    {
        metadata.geoTiff = readGeoTiffTags(directory);
        if (directory.has(42112))
        {
            metadata.attributes["tiff.gdal_metadata"] = ascii(directory, 42112);
        }
    }
} // namespace placv::detail
