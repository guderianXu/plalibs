#include <bit>
#include <charconv>
#include <cmath>
#include <limits>

#include "write_tiff_metadata.h"

namespace placv::detail
{
    namespace
    {
        void append(std::vector<std::uint8_t>& bytes, std::uint64_t value, unsigned size, bool little)
        {
            for (unsigned i = 0; i < size; ++i)
            {
                bytes.push_back(static_cast<std::uint8_t>(value >> (8 * (little ? i : size - i - 1))));
            }
        }
        std::string noData(const ImageMetadata& metadata)
        {
            std::optional<double> value;
            bool missing = false;
            for (const BandMetadata& band : metadata.bands)
            {
                if (!band.noData)
                {
                    missing = true;
                    continue;
                }
                if (value && *value != *band.noData && !(std::isnan(*value) && std::isnan(*band.noData)))
                {
                    throw ArgumentError("TIFF GDAL_NODATA requires the same NoData value for all bands");
                }
                value = band.noData;
            }
            if (value && missing)
            {
                throw ArgumentError("TIFF GDAL_NODATA cannot represent NoData on only some bands");
            }
            if (!value)
            {
                return {};
            }
            char text[128];
            const std::to_chars_result converted = std::to_chars(text,
                                                                 text + sizeof(text),
                                                                 *value,
                                                                 std::chars_format::general,
                                                                 std::numeric_limits<double>::max_digits10);
            if (converted.ec != std::errc{})
            {
                throw ArgumentError("Cannot encode TIFF NoData value");
            }
            return {text, converted.ptr};
        }
        void ascii(std::vector<TiffTag>& tags, std::uint16_t id, const std::string& text)
        {
            if (text.empty())
            {
                return;
            }
            std::vector<std::uint8_t> data(text.begin(), text.end());
            if (data.back() != 0)
            {
                data.push_back(0);
            }
            const std::uint64_t count = data.size();
            tags.push_back({id, 2, count, std::move(data)});
        }
    } // namespace
    bool hasTiffSpatialMetadata(const ImageMetadata& metadata)
    {
        if (metadata.geoTiff || metadata.attributes.contains("tiff.gdal_metadata"))
        {
            return true;
        }
        for (const BandMetadata& band : metadata.bands)
        {
            if (band.noData)
            {
                return true;
            }
        }
        return false;
    }
    void validateTiffMetadata(const ImageMetadata& metadata, const ImageInfo& info)
    {
        if (!metadata.bands.empty() && metadata.bands.size() != info.bands)
        {
            throw ArgumentError("Output band metadata count must match image bands");
        }
        if (metadata.geoTiff)
        {
            metadata.geoTiff->validate();
        }
        static_cast<void>(noData(metadata));
    }
    std::vector<TiffTag> tiffMetadataTags(const ImageMetadata& metadata, bool little)
    {
        std::vector<TiffTag> tags;
        if (metadata.geoTiff)
        {
            const GeoTiffMetadata& geo = *metadata.geoTiff;
            for (const std::uint16_t tag : {std::uint16_t{33550},
                                            std::uint16_t{33922},
                                            std::uint16_t{34264},
                                            std::uint16_t{34736},
                                            std::uint16_t{50844}})
            {
                const std::vector<double>& values = tag == 33550   ? geo.modelPixelScale
                                                    : tag == 33922 ? geo.modelTiepoints
                                                    : tag == 34264 ? geo.modelTransformation
                                                    : tag == 34736 ? geo.doubleParams
                                                                   : geo.rpcCoefficients;
                if (values.empty())
                {
                    continue;
                }
                std::vector<std::uint8_t> data;
                for (const double value : values)
                {
                    append(data, std::bit_cast<std::uint64_t>(value), 8, little);
                }
                tags.push_back({tag, 12, values.size(), std::move(data)});
            }
            if (!geo.keyDirectory.empty())
            {
                std::vector<std::uint8_t> data;
                for (const std::uint16_t value : geo.keyDirectory)
                {
                    append(data, value, 2, little);
                }
                tags.push_back({34735, 3, geo.keyDirectory.size(), std::move(data)});
            }
            ascii(tags, 34737, geo.asciiParams);
        }
        const std::map<std::string, std::string>::const_iterator xml = metadata.attributes.find("tiff.gdal_metadata");
        if (xml != metadata.attributes.end())
        {
            ascii(tags, 42112, xml->second);
        }
        ascii(tags, 42113, noData(metadata));
        return tags;
    }
} // namespace placv::detail
