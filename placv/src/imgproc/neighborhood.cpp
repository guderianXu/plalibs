#include "output.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace placv
{
    namespace
    {
        void medianByteRows(ConstImageView source, ImageView destination, std::size_t kernel_size, BorderMode border)
        {
            const std::ptrdiff_t radius = static_cast<std::ptrdiff_t>(kernel_size / 2);
            const std::size_t rank = kernel_size * kernel_size / 2;
            std::array<std::size_t, 256> counts{};
            for (std::size_t y = 0; y < source.height(); ++y)
            {
                const std::span<std::uint8_t> output = destination.row<std::uint8_t>(y);
                for (std::size_t c = 0; c < source.bands(); ++c)
                {
                    counts.fill(0);
                    for (std::size_t ky = 0; ky < kernel_size; ++ky)
                    {
                        const std::size_t sy = detail::borderIndex(
                            y, static_cast<std::ptrdiff_t>(ky) - radius, source.height(), border);
                        const std::span<const std::uint8_t> row = source.row<std::uint8_t>(sy);
                        for (std::size_t kx = 0; kx < kernel_size; ++kx)
                        {
                            const std::size_t sx = detail::borderIndex(
                                0, static_cast<std::ptrdiff_t>(kx) - radius, source.width(), border);
                            ++counts[row[sx * source.bands() + c]];
                        }
                    }
                    std::size_t below = 0;
                    std::size_t median = 0;
                    while (below + counts[median] <= rank)
                    {
                        below += counts[median++];
                    }
                    output[c] = static_cast<std::uint8_t>(median);
                    for (std::size_t x = 1; x < source.width(); ++x)
                    {
                        const std::size_t left = detail::borderIndex(x - 1, -radius, source.width(), border);
                        const std::size_t right = detail::borderIndex(x - 1, radius + 1, source.width(), border);
                        for (std::size_t ky = 0; ky < kernel_size; ++ky)
                        {
                            const std::size_t sy = detail::borderIndex(
                                y, static_cast<std::ptrdiff_t>(ky) - radius, source.height(), border);
                            const std::span<const std::uint8_t> row = source.row<std::uint8_t>(sy);
                            const std::uint8_t removed = row[left * source.bands() + c];
                            const std::uint8_t added = row[right * source.bands() + c];
                            --counts[removed];
                            ++counts[added];
                            below -= removed < median;
                            below += added < median;
                        }
                        while (below > rank)
                        {
                            below -= counts[--median];
                        }
                        while (below + counts[median] <= rank)
                        {
                            below += counts[median++];
                        }
                        output[x * source.bands() + c] = static_cast<std::uint8_t>(median);
                    }
                }
            }
        }
    } // namespace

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
        if (source.pixelType() == PixelType::UInt8 && kernel_size >= 7 && kernel_size <= 255)
        {
            medianByteRows(source, destination, kernel_size, border);
            return;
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
