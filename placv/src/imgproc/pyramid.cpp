#include "output.h"

namespace placv
{
    namespace
    {
        constexpr std::array<double, 5> weights{1, 4, 6, 4, 1};

        ImageInfo downInfo(ConstImageView source)
        {
            detail::validate(source);
            ImageInfo info = source.info();
            info.width = info.width / 2 + info.width % 2;
            info.height = info.height / 2 + info.height % 2;
            return info;
        }
        ImageInfo upInfo(ConstImageView source, std::size_t width, std::size_t height)
        {
            detail::validate(source);
            if (source.width() > SIZE_MAX / 2 || source.height() > SIZE_MAX / 2)
            {
                throw ResourceError("Pyramid upsample dimensions overflow");
            }
            ImageInfo info = source.info();
            const std::size_t twice_width = 2 * info.width, twice_height = 2 * info.height;
            info.width = width == 0 ? twice_width : width;
            info.height = height == 0 ? twice_height : height;
            if (info.width < twice_width - 1 || info.width - (twice_width - 1) > 2 || info.height < twice_height - 1 ||
                info.height - (twice_height - 1) > 2)
            {
                throw ArgumentError("Pyramid upsample dimensions must be twice the source size, plus/minus one");
            }
            info.validate();
            return info;
        }

        template <typename T, bool Up> void pyramidRows(ConstImageView source, ImageView destination, BorderMode border)
        {
            const std::size_t cache_count = std::min<std::size_t>(Up ? 3 : 5, source.height());
            ImageInfo cache_info = destination.info();
            cache_info.height = cache_count;
            cache_info.pixelType = PixelType::Float64;
            cache_info.validate();
            const std::size_t row_size = cache_info.width * cache_info.bands;
            std::vector<double> cache(cache_info.sampleCount());
            std::vector<double> accumulation(row_size);
            std::vector<std::size_t> cached_rows(cache_count, source.height());
            const std::size_t lattice_width = Up ? 2 * source.width() : source.width();
            const std::size_t lattice_height = Up ? 2 * source.height() : source.height();
            const double divisor = Up ? 8.0 : 16.0;
            for (std::size_t y = 0; y < destination.height(); ++y)
            {
                std::fill(accumulation.begin(), accumulation.end(), 0.0);
                const std::size_t center_y = Up ? y : 2 * y;
                for (std::size_t ky = 0; ky < 5; ++ky)
                {
                    // A requested +1 upsample output is a crop of the infinite reflected lattice.
                    const std::size_t lattice_y =
                        detail::borderIndex(std::min(center_y, lattice_height - 1),
                                            static_cast<std::ptrdiff_t>(ky) - 2 + (center_y == lattice_height ? 1 : 0),
                                            lattice_height,
                                            border);
                    if constexpr (Up)
                    {
                        if (lattice_y % 2 != 0)
                        {
                            continue;
                        }
                    }
                    const std::size_t sy = Up ? lattice_y / 2 : lattice_y;
                    const std::size_t slot = sy % cache_count;
                    std::span<double> row(cache.data() + slot * row_size, row_size);
                    if (cached_rows[slot] != sy)
                    {
                        const std::span<const T> input = source.row<T>(sy);
                        std::fill(row.begin(), row.end(), 0.0);
                        for (std::size_t x = 0; x < destination.width(); ++x)
                        {
                            const std::size_t center_x = Up ? x : 2 * x;
                            for (std::size_t kx = 0; kx < 5; ++kx)
                            {
                                const std::size_t lattice_x = detail::borderIndex(
                                    std::min(center_x, lattice_width - 1),
                                    static_cast<std::ptrdiff_t>(kx) - 2 + (center_x == lattice_width ? 1 : 0),
                                    lattice_width,
                                    border);
                                if constexpr (Up)
                                {
                                    if (lattice_x % 2 != 0)
                                    {
                                        continue;
                                    }
                                }
                                const std::size_t sx = Up ? lattice_x / 2 : lattice_x;
                                for (std::size_t c = 0; c < source.bands(); ++c)
                                {
                                    row[x * source.bands() + c] +=
                                        (weights[kx] / divisor) * input[sx * source.bands() + c];
                                }
                            }
                        }
                        cached_rows[slot] = sy;
                    }
                    for (std::size_t i = 0; i < row_size; ++i)
                    {
                        accumulation[i] += (weights[ky] / divisor) * row[i];
                    }
                }
                std::span<T> output = destination.row<T>(y);
                for (std::size_t i = 0; i < row_size; ++i)
                {
                    output[i] = detail::cast<T>(accumulation[i]);
                }
            }
        }
    } // namespace

    void pyrDown(ConstImageView source, ImageView destination, BorderMode border)
    {
        const ImageInfo info = downInfo(source);
        detail::validateBorder(border);
        detail::validateDestination(destination, info);
        detail::disjoint(source, destination);
        detail::dispatch(source.pixelType(),
                         [&]<typename T>() -> void { pyramidRows<T, false>(source, destination, border); });
    }
    void pyrDown(ConstImageView source, Image& destination, BorderMode border)
    {
        detail::writeImage(destination,
                           downInfo(source),
                           {source},
                           [&](ImageView output) -> void { pyrDown(source, output, border); });
    }
    Image pyrDown(ConstImageView source, BorderMode border)
    {
        Image output;
        pyrDown(source, output, border);
        return output;
    }
    void pyrUp(ConstImageView source, ImageView destination)
    {
        const ImageInfo info = upInfo(source, destination.width(), destination.height());
        detail::validateDestination(destination, info);
        detail::disjoint(source, destination);
        detail::dispatch(source.pixelType(),
                         [&]<typename T>() -> void
                         { pyramidRows<T, true>(source, destination, BorderMode::Reflect101); });
    }
    void pyrUp(ConstImageView source, Image& destination, Size size)
    {
        detail::writeImage(destination,
                           upInfo(source, size.width, size.height),
                           {source},
                           [&](ImageView output) -> void { pyrUp(source, output); });
    }
    Image pyrUp(ConstImageView source, Size size)
    {
        Image output;
        pyrUp(source, output, size);
        return output;
    }
    std::vector<Image> buildGaussianPyramid(ConstImageView source, std::size_t levels, BorderMode border)
    {
        detail::validate(source);
        detail::validateBorder(border);
        if (levels == 0)
        {
            throw ArgumentError("Pyramid levels must be positive and include the original");
        }
        std::vector<Image> pyramid;
        pyramid.push_back(convertTo(source, source.pixelType()));
        while (pyramid.size() < levels && (pyramid.back().width() > 1 || pyramid.back().height() > 1))
        {
            pyramid.push_back(pyrDown(pyramid.back(), border));
        }
        return pyramid;
    }
} // namespace placv
