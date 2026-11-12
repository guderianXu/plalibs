#include "detail.h"

#include <bit>
#include <cstdint>
#include <span>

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

        bool exactFloatAverages(std::span<const float> top, std::span<const float> bottom)
        {
            std::uint32_t minimum_top = 255, minimum_bottom = 255;
            std::uint32_t maximum_top = 0, maximum_bottom = 0;
            std::uint32_t negative_zero = 0;
            for (std::size_t i = 0; i < top.size(); ++i)
            {
                const std::uint32_t raw_a = std::bit_cast<std::uint32_t>(top[i]);
                const std::uint32_t raw_b = std::bit_cast<std::uint32_t>(bottom[i]);
                negative_zero |= static_cast<std::uint32_t>(raw_a == 0x80000000U) |
                                 static_cast<std::uint32_t>(raw_b == 0x80000000U);
                const std::uint32_t a = raw_a & 0x7FFFFFFFU;
                const std::uint32_t b = raw_b & 0x7FFFFFFFU;
                const std::uint32_t ae = a >> 23;
                const std::uint32_t be = b >> 23;
                minimum_top = std::min(minimum_top, a == 0 ? 255U : ae);
                minimum_bottom = std::min(minimum_bottom, b == 0 ? 255U : be);
                maximum_top = std::max(maximum_top, ae);
                maximum_bottom = std::max(maximum_bottom, be);
            }
            // Binary32 significands have at most 24 bits. With this conservative
            // exponent span, summing four samples needs at most 51 significant
            // bits, within binary64's 53 bits, even with subnormals/cancellation.
            // Retain the library's lerp evaluation for exceptional/wider-range
            // rows and negative zero, whose lerp sign may depend on the STL.
            const std::uint32_t minimum = std::min(minimum_top, minimum_bottom);
            const std::uint32_t maximum = std::max(maximum_top, maximum_bottom);
            return negative_zero == 0 && maximum != 255 && (minimum == 255 || maximum - minimum <= 25);
        }

        template <std::size_t Bands, bool Exact>
        void resizeHalfFloatRange(const float* top, const float* bottom, float* output,
                                  std::size_t begin, std::size_t end, std::size_t dynamic_bands)
        {
            const std::size_t bands = Bands == 0 ? dynamic_bands : Bands;
            for (std::size_t x = begin; x < end; ++x)
            {
                const std::size_t left = 2 * x * bands;
                for (std::size_t c = 0; c < bands; ++c)
                {
                    if constexpr (Exact)
                    {
                        const double a = (static_cast<double>(top[left + c]) + top[left + bands + c]) * 0.5;
                        const double b = (static_cast<double>(bottom[left + c]) + bottom[left + bands + c]) * 0.5;
                        output[x * bands + c] = static_cast<float>((a + b) * 0.5);
                    }
                    else
                    {
                        output[x * bands + c] = detail::cast<float>(interpolate(
                            interpolate(top[left + c], top[left + bands + c], 0.5),
                            interpolate(bottom[left + c], bottom[left + bands + c], 0.5), 0.5));
                    }
                }
            }
        }

        template <std::size_t Bands>
        void resizeHalfFloat(ConstImageView source, ImageView destination)
        {
            const std::size_t bands = Bands == 0 ? source.bands() : Bands;
            const std::size_t width = destination.width();
            constexpr std::size_t block_width = 128;
            for (std::size_t y = 0; y < destination.height(); ++y)
            {
                const std::span<const float> top = source.row<float>(2 * y);
                const std::span<const float> bottom = source.row<float>(2 * y + 1);
                float* output = destination.row<float>(y).data();
                if (exactFloatAverages(top, bottom))
                {
                    resizeHalfFloatRange<Bands, true>(top.data(), bottom.data(), output, 0, width, bands);
                }
                else if (width <= block_width)
                {
                    resizeHalfFloatRange<Bands, false>(top.data(), bottom.data(), output, 0, width, bands);
                }
                else
                {
                    bool first_block_failed = false;
                    for (std::size_t begin = 0; begin < width;)
                    {
                        const std::size_t end = begin + std::min(block_width, width - begin);
                        const std::size_t input_begin = 2 * begin * bands;
                        const std::size_t input_count = 2 * (end - begin) * bands;
                        if (exactFloatAverages(top.subspan(input_begin, input_count),
                                               bottom.subspan(input_begin, input_count)))
                        {
                            resizeHalfFloatRange<Bands, true>(top.data(), bottom.data(), output, begin, end, bands);
                        }
                        else
                        {
                            resizeHalfFloatRange<Bands, false>(top.data(), bottom.data(), output, begin, end, bands);
                            // Two failed leading blocks suggest dense exceptional
                            // data. Avoid repeatedly scanning the rest of that row.
                            if (begin == block_width && first_block_failed)
                            {
                                resizeHalfFloatRange<Bands, false>(top.data(), bottom.data(), output, end, width, bands);
                                break;
                            }
                            if (begin == 0)
                            {
                                first_block_failed = true;
                            }
                        }
                        begin = end;
                    }
                }
            }
        }

        void resizeLinear(ConstImageView source, ImageView destination)
        {
            if (source.pixelType() == PixelType::Float32 && source.width() % 2 == 0 &&
                source.height() % 2 == 0 && source.width() / 2 == destination.width() &&
                source.height() / 2 == destination.height())
            {
                switch (source.bands())
                {
                case 1: resizeHalfFloat<1>(source, destination); break;
                case 3: resizeHalfFloat<3>(source, destination); break;
                case 4: resizeHalfFloat<4>(source, destination); break;
                default: resizeHalfFloat<0>(source, destination); break;
                }
                return;
            }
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
