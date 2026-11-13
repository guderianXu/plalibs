#include "output.h"

namespace placv
{
    void detail::validateKernel(std::size_t size)
    {
        if (size == 0 || size % 2 == 0)
        {
            throw ArgumentError("Kernel size must be a positive odd integer");
        }
        if (size > static_cast<std::size_t>(PTRDIFF_MAX))
        {
            throw ResourceError("Kernel exceeds representable neighbour offsets");
        }
    }

    void meanBlur(ConstImageView source, ImageView destination, std::size_t kernel_size, BorderMode border)
    {
        detail::validate(source);
        detail::validateKernel(kernel_size);
        detail::validateBorder(border);
        detail::validateDestination(destination, source.info());
        detail::disjoint(source, destination);
        if (detail::meanRunningFilter(source, destination, kernel_size, border))
        {
            return;
        }
        const std::vector<double> kernel(kernel_size, 1.0 / static_cast<double>(kernel_size));
        detail::separableFilter(source, destination, kernel, border);
    }
    void meanBlur(ConstImageView source, Image& destination, std::size_t kernel_size, BorderMode border)
    {
        detail::writeImage(destination,
                           source.info(),
                           {source},
                           [&](ImageView output) -> void { meanBlur(source, output, kernel_size, border); });
    }
    Image meanBlur(ConstImageView source, std::size_t kernel_size, BorderMode border)
    {
        Image output;
        meanBlur(source, output, kernel_size, border);
        return output;
    }

    void medianBlur(ConstImageView source, ImageView destination, std::size_t kernel_size, BorderMode border)
    {
        detail::validate(source);
        detail::validateKernel(kernel_size);
        detail::validateBorder(border);
        detail::validateDestination(destination, source.info());
        detail::disjoint(source, destination);
        if (kernel_size > SIZE_MAX / kernel_size)
        {
            throw ResourceError("Median kernel sample count overflows");
        }
        const ImageInfo info = source.info();
        const std::ptrdiff_t radius = static_cast<std::ptrdiff_t>(kernel_size / 2);
        detail::dispatch(info.pixelType,
                         [&]<typename T>() -> void
                         {
                             std::vector<T> window(kernel_size * kernel_size);
                             for (std::size_t y = 0; y < info.height; ++y)
                             {
                                 std::span<T> output = destination.row<T>(y);
                                 for (std::size_t x = 0; x < info.width; ++x)
                                 {
                                     for (std::size_t c = 0; c < info.bands; ++c)
                                     {
                                         bool has_nan = false;
                                         std::size_t index = 0;
                                         for (std::size_t ky = 0; ky < kernel_size; ++ky)
                                         {
                                             const std::size_t sy = detail::borderIndex(
                                                 y, static_cast<std::ptrdiff_t>(ky) - radius, info.height, border);
                                             const std::span<const T> row = source.row<T>(sy);
                                             for (std::size_t kx = 0; kx < kernel_size; ++kx)
                                             {
                                                 const std::size_t sx = detail::borderIndex(
                                                     x, static_cast<std::ptrdiff_t>(kx) - radius, info.width, border);
                                                 const T value = row[sx * info.bands + c];
                                                 window[index++] = value;
                                                 if constexpr (std::is_floating_point_v<T>)
                                                 {
                                                     has_nan = has_nan || std::isnan(value);
                                                 }
                                             }
                                         }
                                         if (has_nan)
                                         {
                                             output[x * info.bands + c] = std::numeric_limits<T>::quiet_NaN();
                                         }
                                         else
                                         {
                                             std::nth_element(
                                                 window.begin(), window.begin() + window.size() / 2, window.end());
                                             output[x * info.bands + c] = window[window.size() / 2];
                                         }
                                     }
                                 }
                             }
                         });
    }
    void medianBlur(ConstImageView source, Image& destination, std::size_t kernel_size, BorderMode border)
    {
        detail::writeImage(destination,
                           source.info(),
                           {source},
                           [&](ImageView output) -> void { medianBlur(source, output, kernel_size, border); });
    }
    Image medianBlur(ConstImageView source, std::size_t kernel_size, BorderMode border)
    {
        Image output;
        medianBlur(source, output, kernel_size, border);
        return output;
    }
} // namespace placv
