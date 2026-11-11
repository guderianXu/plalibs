#include "detail.h"
#include "mask_detail.h"

namespace placv
{
    namespace
    {
        void validateOptions(ConstImageView source, const StatisticsOptions& options)
        {
            detail::validate(source);
            if (options.mask)
            {
                detail::validateMask(source, *options.mask);
            }
        }

        void validateNormalization(ConstImageView source, double lower, double upper, const StatisticsOptions& options)
        {
            detail::finite(lower);
            detail::finite(upper);
            if (lower > upper)
            {
                throw ArgumentError("Normalization requires lower <= upper");
            }
            validateOptions(source, options);
        }

        template <bool HasNoData, typename T> bool selected(T sample, const StatisticsOptions& options)
        {
            const double value = sample;
            if constexpr (HasNoData)
            {
                if (value == *options.noData)
                {
                    return false;
                }
                if constexpr (std::is_floating_point_v<T>)
                {
                    if (std::isnan(value) && std::isnan(*options.noData))
                    {
                        return false;
                    }
                }
            }
            if constexpr (std::is_floating_point_v<T>)
            {
                if (!std::isfinite(value))
                {
                    if (!options.ignoreNonFinite)
                    {
                        throw ComputationError("Statistics encountered a selected non-finite sample");
                    }
                    return false;
                }
            }
            return true;
        }

        // Choose selection paths once, keeping option checks out of the sample loop.
        template <typename Function> decltype(auto) dispatchSelection(const StatisticsOptions& options, Function&& fn)
        {
            if (options.mask)
            {
                return options.noData ? fn.template operator()<true, true>() : fn.template operator()<true, false>();
            }
            return options.noData ? fn.template operator()<false, true>() : fn.template operator()<false, false>();
        }

        template <typename T, bool HasMask, bool HasNoData, typename Function>
        void forSelectedRows(ConstImageView source, const StatisticsOptions& options, Function&& fn)
        {
            const auto& info = source.info();
            for (std::size_t y = 0; y < info.height; ++y)
            {
                const auto row = source.row<T>(y);
                const std::uint8_t* mask = nullptr;
                if constexpr (HasMask)
                {
                    mask = options.mask->row<std::uint8_t>(y).data();
                }
                const T* pixel = row.data();
                for (std::size_t x = 0; x < info.width; ++x, pixel += info.bands)
                {
                    if constexpr (HasMask)
                    {
                        if (mask[x] == 0)
                        {
                            continue;
                        }
                    }
                    for (std::size_t c = 0; c < info.bands; ++c)
                    {
                        if (selected<HasNoData>(pixel[c], options))
                        {
                            fn(static_cast<double>(pixel[c]), c, x, y);
                        }
                    }
                }
            }
        }

        template <typename Function>
        void forSelected(ConstImageView source, const StatisticsOptions& options, Function&& fn)
        {
            detail::dispatch(source.info().pixelType,
                             [&]<typename T>()
                             {
                                 dispatchSelection(options,
                                                   [&]<bool HasMask, bool HasNoData>()
                                                   { forSelectedRows<T, HasMask, HasNoData>(source, options, fn); });
                             });
        }

        template <typename Band> void updateExtrema(Band& band, double value, std::size_t x, std::size_t y)
        {
            if (value < band.minimum)
            {
                band.minimum = value;
                band.minimumPosition = {x, y};
            }
            if (value > band.maximum)
            {
                band.maximum = value;
                band.maximumPosition = {x, y};
            }
        }

        struct NormalizationRange
        {
            double minimum;
            double maximum;
            double divisor;
            bool halfScale;

            double fraction(double value) const
            {
                if (value <= minimum)
                {
                    return 0.0;
                }
                if (value >= maximum)
                {
                    return 1.0;
                }
                // Halving avoids overflow for opposite-sign extreme finite values.
                const double numerator = halfScale ? value * 0.5 - minimum * 0.5 : value - minimum;
                return std::clamp(numerator / divisor, 0.0, 1.0);
            }
        };

        template <typename S, typename D, bool HasMask, bool HasNoData>
        void normalizeRows(ConstImageView source,
                           ImageView destination,
                           double lower,
                           double upper,
                           std::span<const NormalizationRange> transforms,
                           const StatisticsOptions& options)
        {
            const auto& info = source.info();
            const D invalid = detail::cast<D>(std::numeric_limits<double>::quiet_NaN());
            for (std::size_t y = 0; y < info.height; ++y)
            {
                const auto row = source.row<S>(y);
                auto output = destination.row<D>(y);
                const std::uint8_t* mask = nullptr;
                if constexpr (HasMask)
                {
                    mask = options.mask->row<std::uint8_t>(y).data();
                }
                for (std::size_t x = 0, i = 0; x < info.width; ++x)
                {
                    if constexpr (HasMask)
                    {
                        if (mask[x] == 0)
                        {
                            std::fill_n(output.data() + i, info.bands, invalid);
                            i += info.bands;
                            continue;
                        }
                    }
                    for (std::size_t c = 0; c < info.bands; ++c, ++i)
                    {
                        output[i] = selected<HasNoData>(row[i], options)
                                        ? detail::cast<D>(std::lerp(lower, upper, transforms[c].fraction(row[i])))
                                        : invalid;
                    }
                }
            }
        }
    } // namespace

    std::vector<BandMinMax> minMax(ConstImageView source, const StatisticsOptions& options)
    {
        validateOptions(source, options);
        std::vector<BandMinMax> result(source.info().bands);
        for (auto& band : result)
        {
            band.minimum = band.maximum = std::numeric_limits<double>::quiet_NaN();
        }
        forSelected(source,
                    options,
                    [&](double value, std::size_t c, std::size_t x, std::size_t y)
                    {
                        auto& band = result[c];
                        if (band.count++ == 0)
                        {
                            band.minimum = band.maximum = value;
                            band.minimumPosition = band.maximumPosition = {x, y};
                        }
                        else
                        {
                            updateExtrema(band, value, x, y);
                        }
                    });
        return result;
    }

    std::vector<BandStatistics> statistics(ConstImageView source, const StatisticsOptions& options)
    {
        validateOptions(source, options);
        std::vector<BandStatistics> result(source.info().bands);
        std::vector<double> second_moment(result.size(), 0.0);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (auto& band : result)
        {
            band.minimum = band.maximum = band.mean = band.standardDeviation = nan;
        }
        forSelected(source,
                    options,
                    [&](double value, std::size_t c, std::size_t x, std::size_t y)
                    {
                        auto& band = result[c];
                        if (band.count++ == 0)
                        {
                            band.minimum = band.maximum = band.mean = value;
                            band.minimumPosition = band.maximumPosition = {x, y};
                            return;
                        }
                        updateExtrema(band, value, x, y);
                        const double delta = value - band.mean;
                        band.mean += delta / static_cast<double>(band.count);
                        second_moment[c] += delta * (value - band.mean);
                        if (!std::isfinite(band.mean) || !std::isfinite(second_moment[c]))
                        {
                            throw ResourceError("Statistics exceed double accumulator range");
                        }
                    });
        for (std::size_t c = 0; c < result.size(); ++c)
        {
            if (result[c].count != 0)
            {
                result[c].standardDeviation =
                    std::sqrt(std::max(0.0, second_moment[c] / static_cast<double>(result[c].count)));
            }
        }
        return result;
    }

    std::size_t countNonZero(ConstImageView source)
    {
        detail::validate(source);
        if (source.info().bands != 1)
        {
            throw ArgumentError("countNonZero requires a single-band image");
        }
        std::size_t count = 0;
        detail::dispatch(source.info().pixelType,
                         [&]<typename T>()
                         {
                             for (std::size_t y = 0; y < source.info().height; ++y)
                             {
                                 for (const auto value : source.row<T>(y))
                                 {
                                     count += value != T{};
                                 }
                             }
                         });
        return count;
    }

    void normalizeMinMax(
        ConstImageView source, ImageView destination, double lower, double upper, const StatisticsOptions& options)
    {
        validateNormalization(source, lower, upper, options);
        auto info = source.info();
        info.pixelType = destination.info().pixelType;
        detail::validateDestination(destination, info);
        detail::disjoint(source, destination);
        if (options.mask)
        {
            detail::disjoint(*options.mask, destination);
        }
        // Complete selection validation and allocations before modifying caller-owned pixels.
        const auto ranges = minMax(source, options);
        std::vector<NormalizationRange> transforms;
        transforms.reserve(ranges.size());
        for (const auto& range : ranges)
        {
            const double extent = range.maximum - range.minimum;
            const bool half_scale = std::isinf(extent);
            transforms.push_back({range.minimum,
                                  range.maximum,
                                  half_scale ? range.maximum * 0.5 - range.minimum * 0.5 : extent,
                                  half_scale});
        }
        detail::dispatch(source.info().pixelType,
                         [&]<typename S>()
                         {
                             detail::dispatch(info.pixelType,
                                              [&]<typename D>()
                                              {
                                                  dispatchSelection(
                                                      options,
                                                      [&]<bool HasMask, bool HasNoData>()
                                                      {
                                                          normalizeRows<S, D, HasMask, HasNoData>(
                                                              source, destination, lower, upper, transforms, options);
                                                      });
                                              });
                         });
    }

    Image
    normalizeMinMax(ConstImageView source, double lower, double upper, PixelType type, const StatisticsOptions& options)
    {
        validateNormalization(source, lower, upper, options);
        auto info = source.info();
        info.pixelType = type;
        Image output(info);
        normalizeMinMax(source, output.view(), lower, upper, options);
        return output;
    }
} // namespace placv
