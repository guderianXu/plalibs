#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "placv/imgproc.h"

namespace placv::detail
{
    ImageInfo conversionInfo(ConstImageView source, ColorConversion conversion);

    template <typename Function> decltype(auto) dispatch(PixelType type, Function&& function)
    {
        switch (type)
        {
        case PixelType::UInt8:
            return function.template operator()<std::uint8_t>();
        case PixelType::Int8:
            return function.template operator()<std::int8_t>();
        case PixelType::UInt16:
            return function.template operator()<std::uint16_t>();
        case PixelType::Int16:
            return function.template operator()<std::int16_t>();
        case PixelType::UInt32:
            return function.template operator()<std::uint32_t>();
        case PixelType::Int32:
            return function.template operator()<std::int32_t>();
        case PixelType::Float32:
            return function.template operator()<float>();
        case PixelType::Float64:
            return function.template operator()<double>();
        }
        throw ArgumentError("Unknown processing pixel type");
    }

    inline void validate(ConstImageView source)
    {
        if (source.empty())
        {
            throw ArgumentError("Image processing requires a nonempty image");
        }
        source.info().validate();
    }

    inline void finite(double value)
    {
        if (!std::isfinite(value))
        {
            throw ArgumentError("Processing parameter must be finite");
        }
    }

    inline void validateDestination(ImageView destination, const ImageInfo& expected)
    {
        validate(destination);
        const ImageInfo& actual = destination.info();
        if (actual.width != expected.width || actual.height != expected.height || actual.bands != expected.bands ||
            actual.pixelType != expected.pixelType)
        {
            throw ArgumentError("Destination layout must match the operation's output layout");
        }
    }

    inline void disjoint(ConstImageView source, ImageView destination)
    {
        if (source.overlaps(destination))
        {
            throw ArgumentError("Processing source and destination must not overlap");
        }
    }

    template <typename T> T cast(double value);

    template <typename Function> void transformTo(ConstImageView source, ImageView destination, Function&& function)
    {
        dispatch(source.info().pixelType,
                 [&]<typename S>()
                 {
                     dispatch(destination.info().pixelType,
                              [&]<typename D>()
                              {
                                  for (std::size_t y = 0; y < source.info().height; ++y)
                                  {
                                      const auto input_row = source.row<S>(y);
                                      auto output_row = destination.row<D>(y);
                                      for (std::size_t i = 0; i < input_row.size(); ++i)
                                      {
                                          output_row[i] = cast<D>(function(static_cast<double>(input_row[i]), i, y));
                                      }
                                  }
                              });
                 });
    }

    template <typename T> T cast(double value)
    {
        if constexpr (std::is_integral_v<T>)
        {
            if (std::isnan(value))
            {
                return T{};
            }
            value = std::round(value);
            value = std::clamp(value,
                               static_cast<double>(std::numeric_limits<T>::lowest()),
                               static_cast<double>(std::numeric_limits<T>::max()));
        }
        else if constexpr (std::is_same_v<T, float>)
        {
            if (value > std::numeric_limits<float>::max())
            {
                return std::numeric_limits<float>::infinity();
            }
            if (value < -std::numeric_limits<float>::max())
            {
                return -std::numeric_limits<float>::infinity();
            }
        }
        return static_cast<T>(value);
    }

    inline void matching(ConstImageView left, ConstImageView right)
    {
        validate(left);
        validate(right);
        const auto& a = left.info();
        const auto& b = right.info();
        if (a.width != b.width || a.height != b.height || a.bands != b.bands || a.pixelType != b.pixelType)
        {
            throw ArgumentError("Images must have matching dimensions, types and band counts");
        }
    }

    inline void validateBorder(BorderMode border)
    {
        if (border != BorderMode::Replicate && border != BorderMode::Reflect101)
        {
            throw ArgumentError("Unknown border mode");
        }
    }

    // Offset form avoids converting full image sizes to signed coordinates.
    inline std::size_t borderIndex(std::size_t center, std::ptrdiff_t offset, std::size_t size, BorderMode mode)
    {
        if (size == 1)
        {
            return 0;
        }
        const auto distance = static_cast<std::size_t>(offset < 0 ? -offset : offset);
        if (mode == BorderMode::Replicate)
        {
            return offset < 0 ? (distance > center ? 0 : center - distance)
                              : (distance > size - 1 - center ? size - 1 : center + distance);
        }
        // Reflection periods use unsigned coordinates; validate representability.
        if (size - 1 > std::numeric_limits<std::size_t>::max() / 2)
        {
            throw ResourceError("Image dimension is too large for reflected borders");
        }
        const auto period = 2 * (size - 1);
        const auto step = distance % period;
        auto position = offset < 0 ? (center >= step ? center - step : period - (step - center))
                                   : (step >= period - center ? step - (period - center) : center + step);
        return position < size ? position : period - position;
    }
} // namespace placv::detail
