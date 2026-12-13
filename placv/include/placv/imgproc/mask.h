#pragma once

#include <optional>

#include "placv/core/image.h"
#include "placv/imgproc/types.h"

namespace placv
{
    // All masks are same-sized, single-band UInt8: zero = excluded, nonzero = included.
    // Producers return Gray masks containing exactly 0/255, with no metadata.
    // Owning/view outputs follow the usual reuse/strided-output rules; overlap is rejected.

    // Single-band input of any pixel type. Binary: sample > value; BinaryInverse: sample <= value.
    // Other modes and non-finite thresholds are rejected. NaN/Inf samples always produce zero.
    // This is a predicate only: finite NoData is NOT excluded. Combine with validMask if needed.
    Image thresholdMask(ConstImageView source, double value, ThresholdMode mode = ThresholdMode::Binary);
    void
    thresholdMask(ConstImageView source, Image& destination, double value, ThresholdMode mode = ThresholdMode::Binary);
    void thresholdMask(ConstImageView source,
                       ImageView destination,
                       double value,
                       ThresholdMode mode = ThresholdMode::Binary);
    inline Image thresholdMask(const Image&& source, double value, ThresholdMode mode = ThresholdMode::Binary)
    {
        return thresholdMask(source.view(), value, mode);
    }

    // A pixel is valid only if ALL bands are finite and unequal to their NoData value.
    // Image inputs use per-band metadata NoData; explicit no_data overrides it for ALL bands.
    // Views have no metadata: absent no_data means finite-only, including for ROI views.
    // Equality compares raw values as double; no scale/offset or tolerance is applied.
    // NaN NoData is supported (all non-finite samples are excluded regardless).
    // const Image& safely accepts temporaries because only owning results escape the call.
    Image validMask(const Image& source, std::optional<double> no_data = std::nullopt);
    Image validMask(ConstImageView source, std::optional<double> no_data = std::nullopt);
    void validMask(const Image& source, Image& destination, std::optional<double> no_data = std::nullopt);
    void validMask(ConstImageView source, Image& destination, std::optional<double> no_data = std::nullopt);
    void validMask(const Image& source, ImageView destination, std::optional<double> no_data = std::nullopt);
    void validMask(ConstImageView source, ImageView destination, std::optional<double> no_data = std::nullopt);
} // namespace placv
