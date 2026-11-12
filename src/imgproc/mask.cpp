#include <algorithm>
#include <cmath>
#include <span>
#include <type_traits>

#include "mask_detail.h"
#include "output.h"

namespace placv
{
    namespace
    {
        void validateThreshold(ConstImageView source, double value, ThresholdMode mode)
        {
            detail::validate(source);
            detail::finite(value);
            if (source.bands() != 1)
            {
                throw ArgumentError("thresholdMask requires a single-band image; use inRange for band bounds");
            }
            detail::validateBinaryMode(mode);
        }

        void validityTo(ConstImageView source,
                        ImageView destination,
                        std::span<const BandMetadata> bands,
                        std::optional<double> no_data)
        {
            detail::validate(source);
            detail::validateDestination(destination, detail::maskInfo(source));
            detail::disjoint(source, destination);
            detail::dispatch(source.pixelType(),
                             [&]<typename T>()
                             {
                                 if constexpr (std::is_integral_v<T>)
                                 {
                                     bool has_no_data = no_data.has_value();
                                     if (!has_no_data)
                                     {
                                         for (const BandMetadata& band : bands)
                                         {
                                             has_no_data = has_no_data || band.noData.has_value();
                                         }
                                     }
                                     if (!has_no_data)
                                     {
                                         for (std::size_t y = 0; y < destination.height(); ++y)
                                         {
                                             const std::span<std::uint8_t> row = destination.row<std::uint8_t>(y);
                                             std::fill(row.begin(), row.end(), std::uint8_t{255});
                                         }
                                         return;
                                     }
                                 }
                                 for (std::size_t y = 0; y < source.height(); ++y)
                                 {
                                     const std::span<const T> input = source.row<T>(y);
                                     const std::span<std::uint8_t> output = destination.row<std::uint8_t>(y);
                                     for (std::size_t x = 0; x < source.width(); ++x)
                                     {
                                         bool valid = true;
                                         for (std::size_t band = 0; band < source.bands(); ++band)
                                         {
                                             const double value = static_cast<double>(input[x * source.bands() + band]);
                                             const std::optional<double> excluded =
                                                 no_data ? no_data
                                                         : (bands.empty() ? std::nullopt : bands[band].noData);
                                             if (!std::isfinite(value) || (excluded && value == *excluded))
                                             {
                                                 valid = false;
                                                 break;
                                             }
                                         }
                                         output[x] = valid ? 255 : 0;
                                     }
                                 }
                             });
        }

        void validityTo(ConstImageView source,
                        Image& destination,
                        std::span<const BandMetadata> bands,
                        std::optional<double> no_data)
        {
            detail::writeImage(destination,
                               detail::maskInfo(source),
                               {source},
                               [&](ImageView output) { validityTo(source, output, bands, no_data); });
        }
    } // namespace

    void thresholdMask(ConstImageView source, ImageView destination, double value, ThresholdMode mode)
    {
        validateThreshold(source, value, mode);
        detail::validateDestination(destination, detail::maskInfo(source));
        detail::disjoint(source, destination);
        detail::dispatch(source.pixelType(),
                         [&]<typename T>()
                         {
                             for (std::size_t y = 0; y < source.height(); ++y)
                             {
                                 const std::span<const T> input = source.row<T>(y);
                                 const std::span<std::uint8_t> output = destination.row<std::uint8_t>(y);
                                 for (std::size_t x = 0; x < source.width(); ++x)
                                 {
                                     const double sample = static_cast<double>(input[x]);
                                     const bool pass = mode == ThresholdMode::Binary ? sample > value : sample <= value;
                                     output[x] = std::isfinite(sample) && pass ? 255 : 0;
                                 }
                             }
                         });
    }

    void thresholdMask(ConstImageView source, Image& destination, double value, ThresholdMode mode)
    {
        validateThreshold(source, value, mode);
        detail::writeImage(destination,
                           detail::maskInfo(source),
                           {source},
                           [&](ImageView output) { thresholdMask(source, output, value, mode); });
    }

    Image thresholdMask(ConstImageView source, double value, ThresholdMode mode)
    {
        Image output;
        thresholdMask(source, output, value, mode);
        return output;
    }

    void validMask(ConstImageView source, ImageView destination, std::optional<double> no_data)
    {
        validityTo(source, destination, {}, no_data);
    }

    void validMask(const Image& source, ImageView destination, std::optional<double> no_data)
    {
        validityTo(source.view(), destination, source.metadata().bands, no_data);
    }

    void validMask(ConstImageView source, Image& destination, std::optional<double> no_data)
    {
        validityTo(source, destination, {}, no_data);
    }

    void validMask(const Image& source, Image& destination, std::optional<double> no_data)
    {
        validityTo(source.view(), destination, source.metadata().bands, no_data);
    }

    Image validMask(ConstImageView source, std::optional<double> no_data)
    {
        Image output;
        validMask(source, output, no_data);
        return output;
    }

    Image validMask(const Image& source, std::optional<double> no_data)
    {
        Image output;
        validMask(source, output, no_data);
        return output;
    }
} // namespace placv
