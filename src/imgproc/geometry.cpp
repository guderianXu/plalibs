#include "geometry_math.h"
#include "output.h"

namespace placv
{
    namespace
    {
        double fold(double coordinate, std::size_t size, BorderMode border)
        {
            const double last = static_cast<double>(size - 1);
            if (border == BorderMode::Replicate)
            {
                return std::clamp(coordinate, 0.0, last);
            }
            if (border == BorderMode::Reflect101)
            {
                if (size == 1)
                {
                    return 0;
                }
                const double period = 2 * last;
                coordinate = std::fmod(coordinate, period);
                if (coordinate < 0)
                {
                    coordinate += period;
                }
                return coordinate <= last ? coordinate : period - coordinate;
            }
            return coordinate;
        }
        double mix(double a, double b, double weight)
        {
            if (weight == 0)
            {
                return a;
            }
            if (weight == 1)
            {
                return b;
            }
            return std::isfinite(a) && std::isfinite(b) ? std::lerp(a, b, weight) : (1 - weight) * a + weight * b;
        }
        template <typename T>
        double pixel(ConstImageView source, double x, double y, std::size_t band, double background)
        {
            if (x < 0 || y < 0 || x >= static_cast<double>(source.width()) || y >= static_cast<double>(source.height()))
            {
                return background;
            }
            const std::size_t sx = static_cast<std::size_t>(x);
            const std::size_t sy = static_cast<std::size_t>(y);
            if (sx >= source.width() || sy >= source.height())
            {
                return background;
            }
            return source.row<T>(sy)[sx * source.bands() + band];
        }
        template <typename T>
        T sample(ConstImageView source,
                 double x,
                 double y,
                 std::size_t band,
                 Interpolation interpolation,
                 BorderMode border,
                 double background)
        {
            if (!std::isfinite(x) || !std::isfinite(y))
            {
                return detail::cast<T>(background);
            }
            x = fold(x, source.width(), border);
            y = fold(y, source.height(), border);
            if (interpolation == Interpolation::Nearest)
            {
                return detail::cast<T>(pixel<T>(source, std::floor(x + .5), std::floor(y + .5), band, background));
            }
            if (x < -1 || y < -1 || x >= static_cast<double>(source.width()) ||
                y >= static_cast<double>(source.height()))
            {
                return detail::cast<T>(background);
            }
            const double x0 = std::floor(x), y0 = std::floor(y);
            const double x1 = border == BorderMode::Constant ? x0 + 1 : fold(x0 + 1, source.width(), border);
            const double y1 = border == BorderMode::Constant ? y0 + 1 : fold(y0 + 1, source.height(), border);
            const double top =
                mix(pixel<T>(source, x0, y0, band, background), pixel<T>(source, x1, y0, band, background), x - x0);
            const double bottom =
                mix(pixel<T>(source, x0, y1, band, background), pixel<T>(source, x1, y1, band, background), x - x0);
            return detail::cast<T>(mix(top, bottom, y - y0));
        }
        template <typename Coordinates>
        void warpRows(ConstImageView source,
                      ImageView destination,
                      Coordinates coordinates,
                      Interpolation interpolation,
                      BorderMode border,
                      double background)
        {
            detail::validate(source);
            detail::validateWarp(interpolation, border);
            ImageInfo expected = source.info();
            expected.width = destination.width();
            expected.height = destination.height();
            detail::validateDestination(destination, expected);
            detail::disjoint(source, destination);
            detail::dispatch(
                source.pixelType(),
                [&]<typename T>() -> void
                {
                    for (std::size_t y = 0; y < destination.height(); ++y)
                    {
                        std::span<T> output = destination.row<T>(y);
                        for (std::size_t x = 0; x < destination.width(); ++x)
                        {
                            const std::pair<double, double> position = coordinates(x, y);
                            for (std::size_t c = 0; c < source.bands(); ++c)
                            {
                                output[x * source.bands() + c] = sample<T>(
                                    source, position.first, position.second, c, interpolation, border, background);
                            }
                        }
                    }
                });
        }
        double mapValue(ConstImageView map, std::size_t x, std::size_t y)
        {
            return map.pixelType() == PixelType::Float32 ? static_cast<double>(map.row<float>(y)[x])
                                                         : map.row<double>(y)[x];
        }
        void validateMaps(ConstImageView map_x, ConstImageView map_y)
        {
            for (const ConstImageView map : {map_x, map_y})
            {
                detail::validate(map);
                if (map.bands() != 1 ||
                    (map.pixelType() != PixelType::Float32 && map.pixelType() != PixelType::Float64))
                {
                    throw ArgumentError("Remap coordinates require single-band Float32/Float64 maps");
                }
            }
            if (map_x.width() != map_y.width() || map_x.height() != map_y.height())
            {
                throw ArgumentError("Remap coordinate maps must have matching dimensions");
            }
        }
    } // namespace

    void remap(ConstImageView source,
               ConstImageView map_x,
               ConstImageView map_y,
               ImageView destination,
               const WarpOptions& options)
    {
        validateMaps(map_x, map_y);
        if (destination.width() != map_x.width() || destination.height() != map_x.height())
        {
            throw ArgumentError("Remap destination size must match coordinate maps");
        }
        detail::disjoint(map_x, destination);
        detail::disjoint(map_y, destination);
        warpRows(
            source,
            destination,
            [&](std::size_t x, std::size_t y) -> std::pair<double, double>
            { return {mapValue(map_x, x, y), mapValue(map_y, x, y)}; },
            options.interpolation,
            options.border,
            options.borderValue);
    }
    void remap(ConstImageView source,
               ConstImageView map_x,
               ConstImageView map_y,
               Image& destination,
               const WarpOptions& options)
    {
        validateMaps(map_x, map_y);
        ImageInfo info = source.info();
        info.width = map_x.width();
        info.height = map_x.height();
        detail::writeImage(destination,
                           info,
                           {source, map_x, map_y},
                           [&](ImageView output) { remap(source, map_x, map_y, output, options); });
    }
    Image remap(ConstImageView source, ConstImageView map_x, ConstImageView map_y, const WarpOptions& options)
    {
        Image output;
        remap(source, map_x, map_y, output, options);
        return output;
    }
    void warpPerspective(ConstImageView source,
                         ImageView destination,
                         const PerspectiveTransform& transform,
                         const WarpOptions& options)
    {
        const std::array<double, 9> inverse = detail::inverseTransform(transform);
        warpRows(
            source,
            destination,
            [&](std::size_t x, std::size_t y) -> std::pair<double, double>
            {
                const double px = static_cast<double>(x), py = static_cast<double>(y);
                const double denominator = inverse[6] * px + inverse[7] * py + inverse[8];
                if (denominator == 0)
                {
                    return {NAN, NAN};
                }
                return {(inverse[0] * px + inverse[1] * py + inverse[2]) / denominator,
                        (inverse[3] * px + inverse[4] * py + inverse[5]) / denominator};
            },
            options.interpolation,
            options.border,
            options.borderValue);
    }
    void warpPerspective(ConstImageView source,
                         Image& destination,
                         const PerspectiveTransform& transform,
                         Size size,
                         const WarpOptions& options)
    {
        ImageInfo info = source.info();
        info.width = size.width;
        info.height = size.height;
        detail::writeImage(destination,
                           info,
                           {source},
                           [&](ImageView output) { warpPerspective(source, output, transform, options); });
    }
    Image
    warpPerspective(ConstImageView source, const PerspectiveTransform& transform, Size size, const WarpOptions& options)
    {
        Image output;
        warpPerspective(source, output, transform, size, options);
        return output;
    }
    void warpAffine(ConstImageView source,
                    ImageView destination,
                    const AffineTransform& transform,
                    const WarpOptions& options)
    {
        warpPerspective(source, destination, detail::projective(transform), options);
    }
    void warpAffine(ConstImageView source,
                    Image& destination,
                    const AffineTransform& transform,
                    Size size,
                    const WarpOptions& options)
    {
        warpPerspective(source, destination, detail::projective(transform), size, options);
    }
    Image warpAffine(ConstImageView source, const AffineTransform& transform, Size size, const WarpOptions& options)
    {
        return warpPerspective(source, detail::projective(transform), size, options);
    }
} // namespace placv
