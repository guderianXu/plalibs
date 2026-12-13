#include <bit>

#include "detail.h"

namespace placv
{
    void convertTo(ConstImageView source, ImageView destination, double scale, double offset)
    {
        detail::validate(source);
        detail::finite(scale);
        detail::finite(offset);
        auto info = source.info();
        info.pixelType = destination.info().pixelType;
        detail::validateDestination(destination, info);
        detail::disjoint(source, destination);
        if (scale == 1.0 && offset == 0.0 && source.info().pixelType == info.pixelType)
        {
            detail::dispatch(info.pixelType,
                             [&]<typename T>()
                             {
                                 for (std::size_t y = 0; y < info.height; ++y)
                                 {
                                     const auto row = source.row<T>(y);
                                     std::copy(row.begin(), row.end(), destination.row<T>(y).begin());
                                 }
                             });
            return;
        }
        detail::transformTo(source,
                            destination,
                            [=](double value, std::size_t, std::size_t)
                            { return scale == 1.0 && offset == 0.0 ? value : value * scale + offset; });
    }
    Image convertTo(ConstImageView source, PixelType type, double scale, double offset)
    {
        detail::validate(source);
        detail::finite(scale);
        detail::finite(offset);
        auto info = source.info();
        info.pixelType = type;
        Image output(info);
        convertTo(source, output.view(), scale, offset);
        return output;
    }

    namespace
    {
        template <typename Function>
        void binaryTo(ConstImageView left, ConstImageView right, ImageView destination, Function function)
        {
            detail::matching(left, right);
            detail::validateDestination(destination, left.info());
            detail::disjoint(left, destination);
            detail::disjoint(right, destination);
            detail::dispatch(left.info().pixelType,
                             [&]<typename T>()
                             {
                                 for (std::size_t y = 0; y < left.info().height; ++y)
                                 {
                                     const auto a = left.row<T>(y);
                                     const auto b = right.row<T>(y);
                                     auto row = destination.row<T>(y);
                                     for (std::size_t i = 0; i < a.size(); ++i)
                                     {
                                         row[i] = detail::cast<T>(
                                             function(static_cast<double>(a[i]), static_cast<double>(b[i])));
                                     }
                                 }
                             });
        }

        template <ThresholdMode Mode>
        void thresholdTo(ConstImageView source, ImageView destination, double value, double maximum)
        {
            detail::dispatch(source.info().pixelType,
                             [&]<typename T>()
                             {
                                 const auto high = detail::cast<T>(maximum);
                                 const auto cutoff = detail::cast<T>(value);
                                 for (std::size_t y = 0; y < source.info().height; ++y)
                                 {
                                     const auto row = source.row<T>(y);
                                     auto out = destination.row<T>(y);
                                     for (std::size_t i = 0; i < row.size(); ++i)
                                     {
                                         const auto sample = row[i];
                                         if constexpr (std::is_floating_point_v<T>)
                                         {
                                             if (std::isnan(sample))
                                             {
                                                 out[i] = sample;
                                                 continue;
                                             }
                                         }
                                         const bool above = static_cast<double>(sample) > value;
                                         if constexpr (Mode == ThresholdMode::Binary)
                                         {
                                             if constexpr (std::is_floating_point_v<T>)
                                             {
                                                 // IEEE bit selection avoids an unpredictable branch and
                                                 // preserves signed zero/Inf without multiplying by zero.
                                                 using Bits =
                                                     std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
                                                 out[i] = std::bit_cast<T>(std::bit_cast<Bits>(high) &
                                                                           (Bits{0} - static_cast<Bits>(above)));
                                             }
                                             else
                                             {
                                                 out[i] = above ? high : T{};
                                             }
                                         }
                                         if constexpr (Mode == ThresholdMode::BinaryInverse)
                                         {
                                             if constexpr (std::is_floating_point_v<T>)
                                             {
                                                 using Bits =
                                                     std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
                                                 out[i] = std::bit_cast<T>(std::bit_cast<Bits>(high) &
                                                                           (Bits{0} - static_cast<Bits>(!above)));
                                             }
                                             else
                                             {
                                                 out[i] = above ? T{} : high;
                                             }
                                         }
                                         if constexpr (Mode == ThresholdMode::Truncate)
                                         {
                                             out[i] = above ? cutoff : sample;
                                         }
                                         if constexpr (Mode == ThresholdMode::ToZero)
                                         {
                                             out[i] = above ? sample : T{};
                                         }
                                         if constexpr (Mode == ThresholdMode::ToZeroInverse)
                                         {
                                             out[i] = above ? T{} : sample;
                                         }
                                     }
                                 }
                             });
        }
    } // namespace

    void absdiff(ConstImageView left, ConstImageView right, ImageView destination)
    {
        binaryTo(left, right, destination, [](double a, double b) { return std::abs(a - b); });
    }
    Image absdiff(ConstImageView left, ConstImageView right)
    {
        detail::matching(left, right);
        Image output(left.info());
        absdiff(left, right, output.view());
        return output;
    }
    void
    addWeighted(ConstImageView left, ConstImageView right, ImageView destination, const AddWeightedOptions& options)
    {
        detail::finite(options.alpha);
        detail::finite(options.beta);
        detail::finite(options.gamma);
        binaryTo(left,
                 right,
                 destination,
                 [&](double a, double b) { return options.alpha * a + options.beta * b + options.gamma; });
    }
    Image addWeighted(ConstImageView left, ConstImageView right, const AddWeightedOptions& options)
    {
        detail::matching(left, right);
        detail::finite(options.alpha);
        detail::finite(options.beta);
        detail::finite(options.gamma);
        Image output(left.info());
        addWeighted(left, right, output.view(), options);
        return output;
    }
    void magnitude(ConstImageView x, ConstImageView y, ImageView destination)
    {
        if (x.info().pixelType != PixelType::Float32 && x.info().pixelType != PixelType::Float64)
        {
            throw ArgumentError("magnitude requires Float32 or Float64 images");
        }
        binaryTo(x, y, destination, [](double a, double b) { return std::hypot(a, b); });
    }
    Image magnitude(ConstImageView x, ConstImageView y)
    {
        detail::matching(x, y);
        if (x.info().pixelType != PixelType::Float32 && x.info().pixelType != PixelType::Float64)
        {
            throw ArgumentError("magnitude requires Float32 or Float64 images");
        }
        Image output(x.info());
        magnitude(x, y, output.view());
        return output;
    }

    void threshold(ConstImageView source, ImageView destination, double value, double maximum, ThresholdMode mode)
    {
        detail::validate(source);
        detail::finite(value);
        detail::finite(maximum);
        detail::validateDestination(destination, source.info());
        detail::disjoint(source, destination);
        switch (mode)
        {
        case ThresholdMode::Binary:
            return thresholdTo<ThresholdMode::Binary>(source, destination, value, maximum);
        case ThresholdMode::BinaryInverse:
            return thresholdTo<ThresholdMode::BinaryInverse>(source, destination, value, maximum);
        case ThresholdMode::Truncate:
            return thresholdTo<ThresholdMode::Truncate>(source, destination, value, maximum);
        case ThresholdMode::ToZero:
            return thresholdTo<ThresholdMode::ToZero>(source, destination, value, maximum);
        case ThresholdMode::ToZeroInverse:
            return thresholdTo<ThresholdMode::ToZeroInverse>(source, destination, value, maximum);
        }
        throw ArgumentError("Unknown threshold mode");
    }
    Image threshold(ConstImageView source, double value, double maximum, ThresholdMode mode)
    {
        detail::validate(source);
        detail::finite(value);
        detail::finite(maximum);
        switch (mode)
        {
        case ThresholdMode::Binary:
        case ThresholdMode::BinaryInverse:
        case ThresholdMode::Truncate:
        case ThresholdMode::ToZero:
        case ThresholdMode::ToZeroInverse:
            break;
        default:
            throw ArgumentError("Unknown threshold mode");
        }
        Image output(source.info());
        threshold(source, output.view(), value, maximum, mode);
        return output;
    }

    void
    inRange(ConstImageView source, ImageView destination, std::span<const double> lower, std::span<const double> upper)
    {
        detail::validate(source);
        const auto& info = source.info();
        if (lower.size() != info.bands || upper.size() != info.bands)
        {
            throw ArgumentError("inRange requires one lower/upper bound per band");
        }
        for (std::size_t c = 0; c < info.bands; ++c)
        {
            if (std::isnan(lower[c]) || std::isnan(upper[c]) || lower[c] > upper[c])
            {
                throw ArgumentError("inRange bounds must be ordered and not NaN");
            }
        }
        detail::validateDestination(destination, {info.width, info.height, 1, PixelType::UInt8, ColorModel::Gray});
        detail::disjoint(source, destination);
        detail::dispatch(info.pixelType,
                         [&]<typename T>()
                         {
                             for (std::size_t y = 0; y < info.height; ++y)
                             {
                                 const auto row = source.row<T>(y);
                                 auto output = destination.row<std::uint8_t>(y);
                                 for (std::size_t x = 0; x < info.width; ++x)
                                 {
                                     bool inside = true;
                                     for (std::size_t c = 0; c < info.bands; ++c)
                                     {
                                         const double value = row[x * info.bands + c];
                                         inside = inside && value >= lower[c] && value <= upper[c];
                                     }
                                     output[x] = inside ? 255 : 0;
                                 }
                             }
                         });
    }
    Image inRange(ConstImageView source, std::span<const double> lower, std::span<const double> upper)
    {
        detail::validate(source);
        if (lower.size() != source.info().bands || upper.size() != source.info().bands)
        {
            throw ArgumentError("inRange requires one lower/upper bound per band");
        }
        for (std::size_t c = 0; c < lower.size(); ++c)
        {
            if (std::isnan(lower[c]) || std::isnan(upper[c]) || lower[c] > upper[c])
            {
                throw ArgumentError("inRange bounds must be ordered and not NaN");
            }
        }
        const auto& info = source.info();
        Image output({info.width, info.height, 1, PixelType::UInt8, ColorModel::Gray});
        inRange(source, output.view(), lower, upper);
        return output;
    }
} // namespace placv
