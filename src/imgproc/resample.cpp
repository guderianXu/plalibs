#include "detail.h"

namespace placv
{
    namespace
    {
        struct Coordinate
        {
            std::size_t first;
            std::size_t second;
            double fraction;
        };

        void validateInterpolation(Interpolation interpolation)
        {
            if (interpolation != Interpolation::Nearest && interpolation != Interpolation::Linear)
            {
                throw ArgumentError("Unknown resize interpolation");
            }
        }

        void validateAxis(FlipAxis axis)
        {
            if (axis != FlipAxis::Horizontal && axis != FlipAxis::Vertical && axis != FlipAxis::Both)
            {
                throw ArgumentError("Unknown flip axis");
            }
        }

        std::vector<std::size_t> nearestCoordinates(std::size_t source_size, std::size_t output_size)
        {
            std::vector<std::size_t> result(output_size);
            const auto ratio = static_cast<double>(source_size) / static_cast<double>(output_size);
            for (std::size_t i = 0; i < output_size; ++i)
            {
                result[i] = std::min(static_cast<std::size_t>(static_cast<double>(i) * ratio), source_size - 1);
            }
            return result;
        }

        std::vector<Coordinate> linearCoordinates(std::size_t source_size, std::size_t output_size)
        {
            std::vector<Coordinate> result(output_size);
            const auto ratio = static_cast<double>(source_size) / static_cast<double>(output_size);
            for (std::size_t i = 0; i < output_size; ++i)
            {
                const auto position =
                    std::clamp((static_cast<double>(i) + .5) * ratio - .5, 0.0, static_cast<double>(source_size - 1));
                const auto first = static_cast<std::size_t>(position);
                result[i] = {first, std::min(first + 1, source_size - 1), position - static_cast<double>(first)};
            }
            return result;
        }

        double interpolate(double a, double b, double fraction)
        {
            // Zero-weight NaN/Inf neighbours must not contaminate exact samples.
            if (fraction == 0.0)
            {
                return a;
            }
            if (fraction == 1.0)
            {
                return b;
            }
            if (!std::isfinite(a) || !std::isfinite(b))
            {
                return (1.0 - fraction) * a + fraction * b;
            }
            return std::lerp(a, b, fraction);
        }

        void copyRows(ConstImageView source, ImageView destination)
        {
            detail::dispatch(source.info().pixelType,
                             [&]<typename T>()
                             {
                                 for (std::size_t y = 0; y < source.info().height; ++y)
                                 {
                                     const auto row = source.row<T>(y);
                                     std::copy(row.begin(), row.end(), destination.row<T>(y).begin());
                                 }
                             });
        }

        void resizeNearest(ConstImageView source, ImageView destination)
        {
            const auto& info = destination.info();
            const auto columns = nearestCoordinates(source.info().width, info.width);
            const auto rows = nearestCoordinates(source.info().height, info.height);
            detail::dispatch(info.pixelType,
                             [&]<typename T>()
                             {
                                 for (std::size_t y = 0; y < info.height; ++y)
                                 {
                                     const auto row = source.row<T>(rows[y]);
                                     auto output = destination.row<T>(y);
                                     for (std::size_t x = 0; x < info.width; ++x)
                                     {
                                         std::copy_n(row.data() + columns[x] * info.bands,
                                                     info.bands,
                                                     output.data() + x * info.bands);
                                     }
                                 }
                             });
        }

        void resizeLinear(ConstImageView source, ImageView destination)
        {
            const auto& info = destination.info();
            const auto columns = linearCoordinates(source.info().width, info.width);
            const auto rows = linearCoordinates(source.info().height, info.height);
            detail::dispatch(info.pixelType,
                             [&]<typename T>()
                             {
                                 for (std::size_t y = 0; y < info.height; ++y)
                                 {
                                     const auto& cy = rows[y];
                                     const auto top = source.row<T>(cy.first);
                                     const auto bottom = source.row<T>(cy.second);
                                     auto output = destination.row<T>(y);
                                     for (std::size_t x = 0; x < info.width; ++x)
                                     {
                                         const auto& cx = columns[x];
                                         for (std::size_t c = 0; c < info.bands; ++c)
                                         {
                                             const auto left = cx.first * info.bands + c;
                                             const auto right = cx.second * info.bands + c;
                                             output[x * info.bands + c] = detail::cast<T>(
                                                 interpolate(interpolate(top[left], top[right], cx.fraction),
                                                             interpolate(bottom[left], bottom[right], cx.fraction),
                                                             cy.fraction));
                                         }
                                     }
                                 }
                             });
        }
    } // namespace

    void resize(ConstImageView source, ImageView destination, Interpolation interpolation)
    {
        detail::validate(source);
        validateInterpolation(interpolation);
        auto info = source.info();
        info.width = destination.info().width;
        info.height = destination.info().height;
        detail::validateDestination(destination, info);
        detail::disjoint(source, destination);
        if (source.info().width == info.width && source.info().height == info.height)
        {
            copyRows(source, destination);
        }
        else if (interpolation == Interpolation::Nearest)
        {
            resizeNearest(source, destination);
        }
        else
        {
            resizeLinear(source, destination);
        }
    }

    Image resize(ConstImageView source, Size size, Interpolation interpolation)
    {
        detail::validate(source);
        validateInterpolation(interpolation);
        ImageInfo info = source.info();
        info.width = size.width;
        info.height = size.height;
        info.validate();
        Image output(info);
        resize(source, output.view(), interpolation);
        return output;
    }

    void flip(ConstImageView source, ImageView destination, FlipAxis axis)
    {
        detail::validate(source);
        validateAxis(axis);
        const auto& info = source.info();
        detail::validateDestination(destination, info);
        detail::disjoint(source, destination);
        detail::dispatch(info.pixelType,
                         [&]<typename T>()
                         {
                             if (axis == FlipAxis::Vertical)
                             {
                                 for (std::size_t y = 0; y < info.height; ++y)
                                 {
                                     const auto row = source.row<T>(info.height - 1 - y);
                                     std::copy(row.begin(), row.end(), destination.row<T>(y).begin());
                                 }
                                 return;
                             }
                             for (std::size_t y = 0; y < info.height; ++y)
                             {
                                 const auto row = source.row<T>(axis == FlipAxis::Horizontal ? y : info.height - 1 - y);
                                 auto output = destination.row<T>(y);
                                 if (info.bands == 1)
                                 {
                                     std::reverse_copy(row.begin(), row.end(), output.begin());
                                 }
                                 else
                                 {
                                     for (std::size_t x = 0; x < info.width; ++x)
                                     {
                                         std::copy_n(row.data() + (info.width - 1 - x) * info.bands,
                                                     info.bands,
                                                     output.data() + x * info.bands);
                                     }
                                 }
                             }
                         });
    }

    Image flip(ConstImageView source, FlipAxis axis)
    {
        detail::validate(source);
        validateAxis(axis);
        Image output(source.info());
        flip(source, output.view(), axis);
        return output;
    }
} // namespace placv
