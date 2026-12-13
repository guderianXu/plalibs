#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "placv/core/image.h"
#include "placv/imgproc/types.h"

namespace placv
{
    struct HistogramOptions
    {
        /// Unset: exact bucket count for an inferred UInt8/UInt16 range, otherwise 256.
        std::optional<std::size_t> bins;
        /// Set both bounds, or neither. Unset bounds infer the full UInt8/UInt16 range;
        /// other pixel types require explicit bounds. Explicit zero bins is invalid.
        std::optional<double> lower;
        std::optional<double> upper;
        /// Same-sized single-band UInt8, zero excludes/nonzero includes. Borrowed during the call.
        std::optional<ConstImageView> mask;
    };

    /// Uniform buckets over [lower, upper), including lower and excluding upper.
    /// Selected values outside the interval and nonfinite values are counted separately.
    /// Metadata/NoData are not interpreted. Counts are raw frequencies, not normalized.
    struct Histogram
    {
        std::vector<std::uint64_t> counts;
        double lower = 0;
        double upper = 256;
        std::uint64_t underflow = 0;
        std::uint64_t overflow = 0;
        std::uint64_t nonFinite = 0;
    };

    /// Single-band, all eight types. Defaults give exact UInt8/UInt16 histograms;
    /// other types require explicit bounds. Finite lower < upper and finite width,
    /// positive buckets. Adding only a mask preserves the automatic full range.
    Histogram histogram(ConstImageView source, const HistogramOptions& options = {});

    /// Otsu uses in-range counts only. Ties choose the first bucket, whose lower
    /// edge is returned. A single occupied bucket returns lower. Empty counts,
    /// invalid range/count overflow are rejected; all-zero counts are a ComputationError.
    /// Quantized histograms give an approximate cutoff; exact integer buckets give exact Otsu.
    double otsuThreshold(const Histogram& histogram);
    double otsuThreshold(ConstImageView source);
    Image thresholdOtsu(ConstImageView source, double maximum = 255, ThresholdMode mode = ThresholdMode::Binary);
    /// Reuse the output and return the actual cutoff; one histogram scan per call.
    double thresholdOtsu(ConstImageView source,
                         ImageView destination,
                         double maximum = 255,
                         ThresholdMode mode = ThresholdMode::Binary);
    double thresholdOtsu(ConstImageView source,
                         Image& destination,
                         double maximum = 255,
                         ThresholdMode mode = ThresholdMode::Binary);

    inline Histogram histogram(const Image&& source, const HistogramOptions& options = {})
    {
        return histogram(source.view(), options);
    }
    inline double otsuThreshold(const Image&& source)
    {
        return otsuThreshold(source.view());
    }
    inline Image thresholdOtsu(const Image&& source, double maximum = 255, ThresholdMode mode = ThresholdMode::Binary)
    {
        return thresholdOtsu(source.view(), maximum, mode);
    }
} // namespace placv
