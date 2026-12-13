#pragma once

#include <cstddef>
#include <initializer_list>
#include <optional>
#include <span>
#include <vector>

#include "placv/core/image.h"
#include "placv/imgproc/types.h"
#include "placv/imgproc/filtering.h"
#include "placv/imgproc/geometry.h"
#include "placv/imgproc/mask.h"

namespace placv
{
    // CPU synchronous operations; Image lvalues borrow a read-only view without copying.
    // Inputs may be strided ROIs. All images returned
    // own new storage. Empty inputs are rejected. Views carry no metadata, so
    // output metadata is empty; calibration/NoData are never implicitly applied.
    // validMask(Image) explicitly extracts metadata NoData; raw operators do not skip it.
    // Numeric results use double intermediates. Integers saturate and round halfway
    // away from zero (NaN -> 0, infinities -> limits). Floating results retain NaN/Inf.
    Image convertTo(ConstImageView source, PixelType type, double scale = 1.0, double offset = 0.0);
    // Destination overloads reuse caller-owned storage (including strided ROIs).
    // Destination type determines conversion precision. Inputs and destinations must
    // not overlap; invalid layouts/parameters are rejected before any pixel writes.
    // No metadata is accessible through a view; caller must manage destination metadata.
    void convertTo(ConstImageView source, ImageView destination, double scale = 1.0, double offset = 0.0);
    // Image destinations create the required layout, reuse matching storage and clear
    // metadata on success. Views borrowed from the destination must not be inputs,
    // even when the requested layout differs. Parameter errors preserve destination.
    void convertTo(ConstImageView source, Image& destination, PixelType type, double scale = 1.0, double offset = 0.0);
    std::vector<Image> split(ConstImageView source);
    // Exactly one destination per source band. All matching Gray single-band buffers are
    // reused without pixel/work allocation; mismatching buffers are prepared before writes.
    // Reject overlap with any source pixels, even for destinations requiring replacement.
    // Successful outputs have empty metadata; parameter/allocation failures preserve all outputs.
    void split(ConstImageView source, std::span<Image> destinations);
    Image merge(std::span<const ConstImageView> bands, ColorModel color_model = ColorModel::Unspecified);
    Image merge(std::span<const Image> bands, ColorModel color_model = ColorModel::Unspecified);
    Image merge(std::initializer_list<ConstImageView> bands, ColorModel color_model = ColorModel::Unspecified);

    enum class ColorConversion
    {
        RGBToGray,
        RGBAToGray,
        GrayToRGB,
        RGBAToRGB
    };
    // RGB order, gray = .299 R + .587 G + .114 B; no gamma or alpha compositing.
    // Unspecified input color models are allowed; other models must match conversion.
    Image cvtColor(ConstImageView source, ColorConversion conversion);
    void cvtColor(ConstImageView source, ImageView destination, ColorConversion conversion);
    void cvtColor(ConstImageView source, Image& destination, ColorConversion conversion);
    Image absdiff(ConstImageView left, ConstImageView right);
    void absdiff(ConstImageView left, ConstImageView right, ImageView destination);
    void absdiff(ConstImageView left, ConstImageView right, Image& destination);
    // alpha*left + beta*right + gamma; explicit weights, finite coefficients only.
    Image addWeighted(ConstImageView left, ConstImageView right, const AddWeightedOptions& options);
    void
    addWeighted(ConstImageView left, ConstImageView right, ImageView destination, const AddWeightedOptions& options);
    void addWeighted(ConstImageView left, ConstImageView right, Image& destination, const AddWeightedOptions& options);
    Image magnitude(ConstImageView x, ConstImageView y); // Float32/Float64 only.
    void magnitude(ConstImageView x, ConstImageView y, ImageView destination);
    void magnitude(ConstImageView x, ConstImageView y, Image& destination);

    // Per-sample threshold, preserving type/bands. Floating NaN remains NaN.
    Image
    threshold(ConstImageView source, double value, double maximum = 255.0, ThresholdMode mode = ThresholdMode::Binary);
    void threshold(ConstImageView source,
                   ImageView destination,
                   double value,
                   double maximum = 255.0,
                   ThresholdMode mode = ThresholdMode::Binary);
    void threshold(ConstImageView source,
                   Image& destination,
                   double value,
                   double maximum = 255.0,
                   ThresholdMode mode = ThresholdMode::Binary);
    // Inclusive per-band bounds (one per band). All bands must pass; NaN fails.
    // Returns single-band UInt8 mask, values 0/255.
    Image inRange(ConstImageView source, std::span<const double> lower, std::span<const double> upper);
    void
    inRange(ConstImageView source, ImageView destination, std::span<const double> lower, std::span<const double> upper);
    void
    inRange(ConstImageView source, Image& destination, std::span<const double> lower, std::span<const double> upper);

    struct PixelPosition
    {
        std::size_t x = 0;
        std::size_t y = 0;
    };
    struct BandStatistics
    {
        std::size_t count = 0;
        double minimum = 0.0;
        double maximum = 0.0;
        double mean = 0.0;
        double standardDeviation = 0.0; // Population standard deviation.
        PixelPosition minimumPosition;
        PixelPosition maximumPosition;
    };
    struct BandMinMax
    {
        std::size_t count = 0;
        double minimum = 0.0;
        double maximum = 0.0;
        PixelPosition minimumPosition;
        PixelPosition maximumPosition;
    };
    struct StatisticsOptions
    {
        std::optional<ConstImageView> mask; // Same-sized UInt8 single-band, nonzero = include.
        std::optional<double> noData;       // Explicit raw sample value, applies to all bands.
        bool ignoreNonFinite = true;        // false: reject selected NaN/Inf with ComputationError.
    };
    // Per-band stats, first row-major location wins ties, coordinates relative to ROI.
    // No valid samples: count=0, numeric statistics=NaN; positions are unspecified.
    // Throws ResourceError if finite inputs overflow the double moment accumulator.
    std::vector<BandStatistics> statistics(ConstImageView source, const StatisticsOptions& options = {});
    // Extrema only: avoids moment accumulation and its overflow restrictions.
    std::vector<BandMinMax> minMax(ConstImageView source, const StatisticsOptions& options = {});
    std::size_t countNonZero(ConstImageView source); // Single-band; NaN counts as nonzero.
    // Per-band min/max normalization over selected finite samples. Constant -> lower.
    // Excluded/invalid samples -> NaN for floats, zero for integers. Empty selection allowed.
    Image normalizeMinMax(
        ConstImageView source, double lower, double upper, PixelType type, const StatisticsOptions& options = {});
    void normalizeMinMax(ConstImageView source,
                         ImageView destination,
                         double lower,
                         double upper,
                         const StatisticsOptions& options = {});
    void normalizeMinMax(ConstImageView source,
                         Image& destination,
                         double lower,
                         double upper,
                         PixelType type,
                         const StatisticsOptions& options = {});

    // Nearest: floor(dst * srcSize / dstSize). Linear: half-pixel centers,
    // clamped edge samples. Output type/bands preserved. No antialiasing on reduction.
    Image resize(ConstImageView source, Size size, Interpolation interpolation = Interpolation::Linear);
    void resize(ConstImageView source, ImageView destination, Interpolation interpolation = Interpolation::Linear);
    void
    resize(ConstImageView source, Image& destination, Size size, Interpolation interpolation = Interpolation::Linear);
    enum class FlipAxis
    {
        Horizontal,
        Vertical,
        Both
    };
    Image flip(ConstImageView source, FlipAxis axis);
    void flip(ConstImageView source, ImageView destination, FlipAxis axis);
    void flip(ConstImageView source, Image& destination, FlipAxis axis);

    // Positive odd kernel size and finite sigma > 0; normalized separable Gaussian.
    // Borders are relative to the supplied ROI, including for non-contiguous views.
    Image gaussianBlur(ConstImageView source,
                       std::size_t kernel_size,
                       double sigma,
                       BorderMode border = BorderMode::Reflect101);
    void gaussianBlur(ConstImageView source,
                      ImageView destination,
                      std::size_t kernel_size,
                      double sigma,
                      BorderMode border = BorderMode::Reflect101);
    void gaussianBlur(ConstImageView source,
                      Image& destination,
                      std::size_t kernel_size,
                      double sigma,
                      BorderMode border = BorderMode::Reflect101);
    // 3x3 first derivative only: (dx,dy)=(1,0) or (0,1), no implicit 1/8 scale.
    // Float32/64 destination required to preserve negative gradients.
    Image sobel(ConstImageView source, unsigned dx, unsigned dy, const SobelOptions& options = {});
    void
    sobel(ConstImageView source, ImageView destination, unsigned dx, unsigned dy, const SobelOptions& options = {});
    void sobel(ConstImageView source, Image& destination, unsigned dx, unsigned dy, const SobelOptions& options = {});
    inline Image convertTo(const Image&& source, PixelType type, double scale = 1.0, double offset = 0.0)
    {
        return convertTo(source.view(), type, scale, offset);
    }
    inline std::vector<Image> split(const Image&& source)
    {
        return split(source.view());
    }
    inline Image cvtColor(const Image&& source, ColorConversion conversion)
    {
        return cvtColor(source.view(), conversion);
    }
    inline Image
    threshold(const Image&& source, double value, double maximum = 255.0, ThresholdMode mode = ThresholdMode::Binary)
    {
        return threshold(source.view(), value, maximum, mode);
    }
    inline Image inRange(const Image&& source, std::span<const double> lower, std::span<const double> upper)
    {
        return inRange(source.view(), lower, upper);
    }
    inline std::vector<BandStatistics> statistics(const Image&& source, const StatisticsOptions& options = {})
    {
        return statistics(source.view(), options);
    }
    inline std::vector<BandMinMax> minMax(const Image&& source, const StatisticsOptions& options = {})
    {
        return minMax(source.view(), options);
    }
    inline std::size_t countNonZero(const Image&& source)
    {
        return countNonZero(source.view());
    }
    inline Image normalizeMinMax(
        const Image&& source, double lower, double upper, PixelType type, const StatisticsOptions& options = {})
    {
        return normalizeMinMax(source.view(), lower, upper, type, options);
    }
    inline Image resize(const Image&& source, Size size, Interpolation interpolation = Interpolation::Linear)
    {
        return resize(source.view(), size, interpolation);
    }
    inline Image flip(const Image&& source, FlipAxis axis)
    {
        return flip(source.view(), axis);
    }
    inline Image gaussianBlur(const Image&& source,
                              std::size_t kernel_size,
                              double sigma,
                              BorderMode border = BorderMode::Reflect101)
    {
        return gaussianBlur(source.view(), kernel_size, sigma, border);
    }
    inline Image sobel(const Image&& source, unsigned dx, unsigned dy, const SobelOptions& options = {})
    {
        return sobel(source.view(), dx, dy, options);
    }

    template <detail::ImageInput L, detail::ImageInput R>
        requires(detail::TemporaryImageInput<L> || detail::TemporaryImageInput<R>)
    Image absdiff(L&& left, R&& right)
    {
        return absdiff(detail::inputView(left), detail::inputView(right));
    }
    template <detail::ImageInput L, detail::ImageInput R>
        requires(detail::TemporaryImageInput<L> || detail::TemporaryImageInput<R>)
    Image magnitude(L&& x, R&& y)
    {
        return magnitude(detail::inputView(x), detail::inputView(y));
    }
    template <detail::ImageInput L, detail::ImageInput R>
        requires(detail::TemporaryImageInput<L> || detail::TemporaryImageInput<R>)
    Image addWeighted(L&& left, R&& right, const AddWeightedOptions& options)
    {
        return addWeighted(detail::inputView(left), detail::inputView(right), options);
    }
} // namespace placv
