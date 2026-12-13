#include <limits>

#include "mask_detail.h"
#include "output.h"

namespace placv
{
    namespace
    {
        void validateRange(double lower, double upper, std::size_t bins)
        {
            detail::finite(lower);
            detail::finite(upper);
            if (bins == 0 || lower >= upper || !std::isfinite(upper - lower))
            {
                throw ArgumentError("Histogram requires positive bins and a finite positive range width");
            }
            if (bins > std::vector<std::uint64_t>{}.max_size())
            {
                throw ResourceError("Histogram bucket storage exceeds addressable container limits");
            }
            if ((upper - lower) / static_cast<double>(bins) == 0)
            {
                throw ArgumentError("Histogram bucket width underflows double precision");
            }
        }
    } // namespace

    Histogram histogram(ConstImageView source, const HistogramOptions& options)
    {
        detail::validate(source);
        if (source.bands() != 1)
        {
            throw ArgumentError("Histogram requires a single-band image");
        }
        if (options.lower.has_value() != options.upper.has_value())
        {
            throw ArgumentError("Histogram requires both range bounds or neither");
        }
        const bool native_integer = source.pixelType() == PixelType::UInt8 || source.pixelType() == PixelType::UInt16;
        if (!options.lower && !native_integer)
        {
            throw ArgumentError("This histogram pixel type requires explicit lower/upper bounds");
        }
        const std::size_t native_bins = source.pixelType() == PixelType::UInt8 ? 256 : 65536;
        const std::size_t bins = options.bins.value_or(options.lower ? 256 : native_bins);
        const double lower = options.lower.value_or(0);
        const double upper = options.upper.value_or(static_cast<double>(native_bins));
        validateRange(lower, upper, bins);
        if (options.mask)
        {
            detail::validateMask(source, *options.mask);
        }
        Histogram result;
        result.lower = lower;
        result.upper = upper;
        result.counts.resize(bins);
        const bool exact =
            native_integer && lower == 0 && upper == static_cast<double>(native_bins) && bins == native_bins;
        if (exact)
        {
            // Direct integer indexing avoids per-pixel floating-point range mapping.
            detail::dispatch(source.pixelType(),
                             [&]<typename T>() -> void
                             {
                                 for (std::size_t y = 0; y < source.height(); ++y)
                                 {
                                     const std::span<const T> row = source.row<T>(y);
                                     const std::span<const std::uint8_t> mask = options.mask
                                                                                    ? options.mask->row<std::uint8_t>(y)
                                                                                    : std::span<const std::uint8_t>{};
                                     for (std::size_t x = 0; x < row.size(); ++x)
                                     {
                                         if (mask.empty() || mask[x] != 0)
                                         {
                                             ++result.counts[static_cast<std::size_t>(row[x])];
                                         }
                                     }
                                 }
                             });
            return result;
        }
        const double width = upper - lower;
        detail::dispatch(source.pixelType(),
                         [&]<typename T>() -> void
                         {
                             for (std::size_t y = 0; y < source.height(); ++y)
                             {
                                 const std::span<const T> row = source.row<T>(y);
                                 const std::span<const std::uint8_t> mask = options.mask
                                                                                ? options.mask->row<std::uint8_t>(y)
                                                                                : std::span<const std::uint8_t>{};
                                 for (std::size_t x = 0; x < row.size(); ++x)
                                 {
                                     if (!mask.empty() && mask[x] == 0)
                                     {
                                         continue;
                                     }
                                     const double value = static_cast<double>(row[x]);
                                     if (!std::isfinite(value))
                                     {
                                         ++result.nonFinite;
                                     }
                                     else if (value < lower)
                                     {
                                         ++result.underflow;
                                     }
                                     else if (value >= upper)
                                     {
                                         ++result.overflow;
                                     }
                                     else
                                     {
                                         const double position = (value - lower) / width * static_cast<double>(bins);
                                         // Rounding may put a value just below upper at bins; clamp before narrowing.
                                         const std::size_t index = position >= static_cast<double>(bins)
                                                                       ? bins - 1
                                                                       : static_cast<std::size_t>(position);
                                         ++result.counts[index];
                                     }
                                 }
                             }
                         });
        return result;
    }

    double otsuThreshold(const Histogram& histogram)
    {
        const std::vector<std::uint64_t>& counts = histogram.counts;
        validateRange(histogram.lower, histogram.upper, counts.size());
        std::uint64_t total = 0;
        double sum = 0;
        for (std::size_t i = 0; i < counts.size(); ++i)
        {
            if (counts[i] > UINT64_MAX - total)
            {
                throw ResourceError("Histogram count sum overflows uint64");
            }
            total += counts[i];
            sum += static_cast<double>(i) * static_cast<double>(counts[i]);
        }
        if (total == 0)
        {
            throw ComputationError("Otsu requires at least one in-range histogram sample");
        }
        std::uint64_t background = 0;
        double background_sum = 0;
        double best_score = -1;
        std::size_t best_index = 0;
        for (std::size_t i = 0; i < counts.size(); ++i)
        {
            background += counts[i];
            background_sum += static_cast<double>(i) * static_cast<double>(counts[i]);
            if (background == 0 || background == total)
            {
                continue;
            }
            const std::uint64_t foreground = total - background;
            const double difference = background_sum / static_cast<double>(background) -
                                      (sum - background_sum) / static_cast<double>(foreground);
            const double score = (static_cast<double>(background) / static_cast<double>(total)) *
                                 (static_cast<double>(foreground) / static_cast<double>(total)) * difference *
                                 difference;
            if (score > best_score)
            {
                best_score = score;
                best_index = i;
            }
        }
        return histogram.lower + (histogram.upper - histogram.lower) *
                                     (static_cast<double>(best_index) / static_cast<double>(counts.size()));
    }

    double otsuThreshold(ConstImageView source)
    {
        return otsuThreshold(histogram(source));
    }
} // namespace placv
