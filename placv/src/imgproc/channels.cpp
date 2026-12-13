#include <utility>

#include "detail.h"

namespace placv
{
    void split(ConstImageView source, std::span<Image> destinations)
    {
        detail::validate(source);
        const ImageInfo& info = source.info();
        if (destinations.size() != info.bands)
        {
            throw ArgumentError("split requires exactly one destination per source band");
        }
        const ImageInfo band_info{info.width, info.height, 1, info.pixelType, ColorModel::Gray};
        bool replace = false;
        for (Image& destination : destinations)
        {
            detail::disjoint(source, destination.view());
            replace = replace || destination.info() != band_info;
        }
        // Keep the fully matching hot path free of pixel and header-array allocations.
        if (replace)
        {
            std::vector<Image> replacements(destinations.size());
            for (std::size_t c = 0; c < destinations.size(); ++c)
            {
                if (destinations[c].info() != band_info)
                {
                    replacements[c] = Image(band_info);
                }
            }
            for (std::size_t c = 0; c < destinations.size(); ++c)
            {
                if (!replacements[c].empty())
                {
                    destinations[c] = std::move(replacements[c]);
                }
            }
        }
        detail::dispatch(info.pixelType,
                         [&]<typename T>()
                         {
                             for (std::size_t y = 0; y < info.height; ++y)
                             {
                                 const std::span<const T> row = source.row<T>(y);
                                 for (std::size_t c = 0; c < info.bands; ++c)
                                 {
                                     const std::span<T> destination = destinations[c].row<T>(y);
                                     for (std::size_t x = 0; x < info.width; ++x)
                                     {
                                         destination[x] = row[x * info.bands + c];
                                     }
                                 }
                             }
                         });
        for (Image& destination : destinations)
        {
            destination.create(band_info);
        }
    }

    std::vector<Image> split(ConstImageView source)
    {
        detail::validate(source);
        const ImageInfo& info = source.info();
        std::vector<Image> output;
        output.reserve(info.bands);
        for (std::size_t c = 0; c < info.bands; ++c)
        {
            output.emplace_back(ImageInfo{info.width, info.height, 1, info.pixelType, ColorModel::Gray});
        }
        split(source, std::span<Image>(output));
        return output;
    }

    namespace
    {
        template <typename Band> Image mergeBands(std::span<const Band> bands, ColorModel color_model)
        {
            if (bands.empty())
            {
                throw ArgumentError("merge requires at least one band");
            }
            auto info = bands.front().info();
            for (const auto& band : bands)
            {
                detail::validate(band);
                const auto& item = band.info();
                if (item.width != info.width || item.height != info.height || item.pixelType != info.pixelType ||
                    item.bands != 1)
                {
                    throw ArgumentError("merge requires equally sized, equally typed single-band inputs");
                }
            }
            info.bands = bands.size();
            info.colorModel = color_model;
            Image output(info);
            detail::dispatch(info.pixelType,
                             [&]<typename T>()
                             {
                                 for (std::size_t y = 0; y < info.height; ++y)
                                 {
                                     auto destination = output.view().row<T>(y);
                                     for (std::size_t c = 0; c < info.bands; ++c)
                                     {
                                         const auto row = bands[c].template row<T>(y);
                                         for (std::size_t x = 0; x < info.width; ++x)
                                         {
                                             destination[x * info.bands + c] = row[x];
                                         }
                                     }
                                 }
                             });
            return output;
        }
    } // namespace

    Image merge(std::span<const ConstImageView> bands, ColorModel color_model)
    {
        return mergeBands(bands, color_model);
    }

    Image merge(std::span<const Image> bands, ColorModel color_model)
    {
        return mergeBands(bands, color_model);
    }

    Image merge(std::initializer_list<ConstImageView> bands, ColorModel color_model)
    {
        return merge(std::span<const ConstImageView>(bands.begin(), bands.size()), color_model);
    }

    namespace detail
    {
        ImageInfo conversionInfo(ConstImageView source, ColorConversion conversion)
        {
            detail::validate(source);
            auto info = source.info();
            std::size_t expected_bands = 0;
            ColorModel expected_model;
            switch (conversion)
            {
            case ColorConversion::RGBToGray:
                expected_bands = 3;
                expected_model = ColorModel::RGB;
                info.bands = 1;
                info.colorModel = ColorModel::Gray;
                break;
            case ColorConversion::RGBAToGray:
                expected_bands = 4;
                expected_model = ColorModel::RGBA;
                info.bands = 1;
                info.colorModel = ColorModel::Gray;
                break;
            case ColorConversion::GrayToRGB:
                expected_bands = 1;
                expected_model = ColorModel::Gray;
                info.bands = 3;
                info.colorModel = ColorModel::RGB;
                break;
            case ColorConversion::RGBAToRGB:
                expected_bands = 4;
                expected_model = ColorModel::RGBA;
                info.bands = 3;
                info.colorModel = ColorModel::RGB;
                break;
            default:
                throw ArgumentError("Unknown color conversion");
            }
            if (source.info().bands != expected_bands ||
                (source.info().colorModel != ColorModel::Unspecified && source.info().colorModel != expected_model))
            {
                throw ArgumentError("Color conversion does not match source bands/color model");
            }
            return info;
        }
    } // namespace detail

    void cvtColor(ConstImageView source, ImageView output, ColorConversion conversion)
    {
        const auto info = detail::conversionInfo(source, conversion);
        const auto expected_bands = source.info().bands;
        detail::validateDestination(output, info);
        if (output.info().colorModel != info.colorModel)
        {
            throw ArgumentError("Color conversion destination must have the resulting color model");
        }
        detail::disjoint(source, output);
        detail::dispatch(info.pixelType,
                         [&]<typename T>()
                         {
                             for (std::size_t y = 0; y < info.height; ++y)
                             {
                                 const auto row = source.row<T>(y);
                                 auto destination = output.row<T>(y);
                                 for (std::size_t x = 0; x < info.width; ++x)
                                 {
                                     const auto start = x * expected_bands;
                                     if (info.bands == 1)
                                     {
                                         destination[x] = detail::cast<T>(.299 * row[start] + .587 * row[start + 1] +
                                                                          .114 * row[start + 2]);
                                     }
                                     else
                                     {
                                         for (std::size_t c = 0; c < 3; ++c)
                                         {
                                             destination[3 * x + c] = row[start + (expected_bands == 1 ? 0 : c)];
                                         }
                                     }
                                 }
                             }
                         });
    }

    Image cvtColor(ConstImageView source, ColorConversion conversion)
    {
        Image output(detail::conversionInfo(source, conversion));
        cvtColor(source, output.view(), conversion);
        return output;
    }
} // namespace placv
