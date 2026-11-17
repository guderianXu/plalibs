#include "output.h"

#include <algorithm>
#include <cstddef>
#include <span>
#include <type_traits>
#include <vector>

namespace placv
{
    namespace
    {
        using Offset = std::pair<std::ptrdiff_t, std::ptrdiff_t>;

        std::vector<Offset> footprint(std::size_t kernel_size, MorphShape shape)
        {
            if (kernel_size > SIZE_MAX / kernel_size)
            {
                throw ResourceError("Morphology kernel sample count overflows");
            }
            const std::ptrdiff_t radius = static_cast<std::ptrdiff_t>(kernel_size / 2);
            std::vector<Offset> offsets;
            for (std::ptrdiff_t dy = -radius; dy <= radius; ++dy)
            {
                std::ptrdiff_t extent = radius;
                if (shape == MorphShape::Ellipse && radius != 0)
                {
                    const double relative = static_cast<double>(dy) / static_cast<double>(radius);
                    extent = static_cast<std::ptrdiff_t>(
                        std::round(static_cast<double>(radius) * std::sqrt(std::max(0.0, 1 - relative * relative))));
                }
                for (std::ptrdiff_t dx = -extent; dx <= extent; ++dx)
                {
                    if (shape != MorphShape::Cross || dx == 0 || dy == 0)
                    {
                        offsets.emplace_back(dx, dy);
                    }
                }
            }
            return offsets;
        }

        template <typename T> T selectExtreme(T left, T right, bool dilating)
        {
            if constexpr (std::is_floating_point_v<T>)
            {
                if (std::isnan(left) || std::isnan(right))
                {
                    return std::numeric_limits<T>::quiet_NaN();
                }
            }
            return dilating ? std::max(left, right) : std::min(left, right);
        }

        std::size_t extendedIndex(std::size_t index, std::size_t length,
                                  std::size_t radius, BorderMode border)
        {
            if (index < radius)
            {
                return detail::borderIndex(0, -static_cast<std::ptrdiff_t>(radius - index), length, border);
            }
            const std::size_t position = index - radius;
            return position < length ? position : detail::borderIndex(
                length - 1, static_cast<std::ptrdiff_t>(position - (length - 1)), length, border);
        }

        template <typename T, typename Load, typename Store>
        void extremeLine(std::size_t length, std::size_t kernel_size, bool dilating,
                         std::span<std::size_t> queue, Load load, Store store)
        {
            std::size_t head = 0;
            std::size_t tail = 0;
            const std::size_t count = length + (kernel_size - 1);
            for (std::size_t index = 0; index < count; ++index)
            {
                if (head != tail && index >= kernel_size && queue[head] <= index - kernel_size)
                {
                    ++head;
                }
                const T value = load(index);
                while (head != tail)
                {
                    const T previous = load(queue[tail - 1]);
                    if (!(dilating ? value > previous : value < previous))
                    {
                        break;
                    }
                    --tail;
                }
                queue[tail++] = index;
                if (index >= kernel_size - 1)
                {
                    store(index - (kernel_size - 1), load(queue[head]));
                }
            }
        }

        template <typename T>
        void integerRectangle(ConstImageView source, ImageView destination, Image& horizontal,
                              std::size_t kernel_size, bool dilating, BorderMode border)
        {
            const ImageInfo& info = source.info();
            const std::size_t radius = kernel_size / 2;
            // The caller bounds the addition. Allocate before touching the output.
            std::vector<std::size_t> queue(std::max(info.width, info.height) + (kernel_size - 1));
            for (std::size_t y = 0; y < info.height; ++y)
            {
                const std::span<const T> input = source.row<T>(y);
                const std::span<T> output = horizontal.row<T>(y);
                for (std::size_t c = 0; c < info.bands; ++c)
                {
                    extremeLine<T>(info.width, kernel_size, dilating, queue,
                        [&](std::size_t index) -> T
                        { return input[extendedIndex(index, info.width, radius, border) * info.bands + c]; },
                        [&](std::size_t x, T value) -> void { output[x * info.bands + c] = value; });
                }
            }
            for (std::size_t i = 0; i < info.width * info.bands; ++i)
            {
                extremeLine<T>(info.height, kernel_size, dilating, queue,
                    [&](std::size_t index) -> T
                    { return horizontal.row<T>(extendedIndex(index, info.height, radius, border))[i]; },
                    [&](std::size_t y, T value) -> void { destination.row<T>(y)[i] = value; });
            }
        }

        void primitive(ConstImageView source,
                       ImageView destination,
                       bool dilating,
                       std::size_t kernel_size,
                       MorphShape shape,
                       BorderMode border)
        {
            const ImageInfo info = source.info();
            const std::ptrdiff_t radius = static_cast<std::ptrdiff_t>(kernel_size / 2);
            if (shape == MorphShape::Rectangle)
            {
                Image horizontal(info);
                detail::dispatch(info.pixelType,
                                 [&]<typename T>() -> void
                                 {
                                     if constexpr (std::is_integral_v<T>)
                                     {
                                         if (kernel_size >= 7 && kernel_size <= 255 &&
                                             std::max(info.width, info.height) <= SIZE_MAX - (kernel_size - 1))
                                         {
                                             integerRectangle<T>(source, destination, horizontal, kernel_size, dilating, border);
                                             return;
                                         }
                                     }
                                     for (std::size_t y = 0; y < info.height; ++y)
                                     {
                                         const std::span<const T> input = source.row<T>(y);
                                         std::span<T> output = horizontal.row<T>(y);
                                         for (std::size_t x = 0; x < info.width; ++x)
                                         {
                                             for (std::size_t c = 0; c < info.bands; ++c)
                                             {
                                                 T value = input[x * info.bands + c];
                                                 for (std::ptrdiff_t dx = -radius; dx <= radius; ++dx)
                                                 {
                                                     const std::size_t sx =
                                                         detail::borderIndex(x, dx, info.width, border);
                                                     value = selectExtreme(value, input[sx * info.bands + c], dilating);
                                                 }
                                                 output[x * info.bands + c] = value;
                                             }
                                         }
                                     }
                                     for (std::size_t y = 0; y < info.height; ++y)
                                     {
                                         std::span<T> output = destination.row<T>(y);
                                         for (std::size_t i = 0; i < output.size(); ++i)
                                         {
                                             T value = horizontal.row<T>(y)[i];
                                             for (std::ptrdiff_t dy = -radius; dy <= radius; ++dy)
                                             {
                                                 const std::size_t sy = detail::borderIndex(y, dy, info.height, border);
                                                 value = selectExtreme(value, horizontal.row<T>(sy)[i], dilating);
                                             }
                                             output[i] = value;
                                         }
                                     }
                                 });
                return;
            }
            const std::vector<Offset> offsets = footprint(kernel_size, shape);
            detail::dispatch(
                info.pixelType,
                [&]<typename T>() -> void
                {
                    for (std::size_t y = 0; y < info.height; ++y)
                    {
                        std::span<T> output = destination.row<T>(y);
                        for (std::size_t x = 0; x < info.width; ++x)
                        {
                            for (std::size_t c = 0; c < info.bands; ++c)
                            {
                                T value = source.row<T>(y)[x * info.bands + c];
                                for (const Offset& offset : offsets)
                                {
                                    const std::size_t sx = detail::borderIndex(x, offset.first, info.width, border);
                                    const std::size_t sy = detail::borderIndex(y, offset.second, info.height, border);
                                    value = selectExtreme(value, source.row<T>(sy)[sx * info.bands + c], dilating);
                                }
                                output[x * info.bands + c] = value;
                            }
                        }
                    }
                });
        }

        Image repeated(ConstImageView source,
                       bool dilating,
                       std::size_t iterations,
                       std::size_t kernel_size,
                       MorphShape shape,
                       BorderMode border)
        {
            if (iterations == 0)
            {
                return convertTo(source, source.pixelType());
            }
            Image first(source.info());
            Image second;
            if (iterations > 1)
            {
                second.create(source.info());
            }
            ConstImageView current = source;
            for (std::size_t i = 0; i < iterations; ++i)
            {
                const ImageView target = i % 2 == 0 ? first.view() : second.view();
                primitive(current, target, dilating, kernel_size, shape, border);
                current = target;
            }
            return iterations % 2 == 1 ? std::move(first) : std::move(second);
        }

        void copyPixels(ConstImageView source, ImageView destination)
        {
            detail::dispatch(source.pixelType(),
                             [&]<typename T>() -> void
                             {
                                 for (std::size_t y = 0; y < source.height(); ++y)
                                 {
                                     const std::span<const T> row = source.row<T>(y);
                                     std::copy(row.begin(), row.end(), destination.row<T>(y).begin());
                                 }
                             });
        }
    } // namespace

    void morphology(ConstImageView source,
                    ImageView destination,
                    MorphOperation operation,
                    std::size_t kernel_size,
                    MorphShape shape,
                    std::size_t iterations,
                    BorderMode border)
    {
        detail::validate(source);
        detail::validateKernel(kernel_size);
        detail::validateBorder(border);
        detail::validateDestination(destination, source.info());
        detail::disjoint(source, destination);
        if (shape != MorphShape::Rectangle && shape != MorphShape::Cross && shape != MorphShape::Ellipse)
        {
            throw ArgumentError("Unknown morphology shape");
        }
        if (operation < MorphOperation::Erode || operation > MorphOperation::BlackHat)
        {
            throw ArgumentError("Unknown morphology operation");
        }
        const bool first_dilates = operation == MorphOperation::Dilate || operation == MorphOperation::Close ||
                                   operation == MorphOperation::BlackHat || operation == MorphOperation::Gradient;
        if ((operation == MorphOperation::Erode || operation == MorphOperation::Dilate) && iterations <= 1)
        {
            if (iterations == 0)
            {
                copyPixels(source, destination);
            }
            else
            {
                primitive(source, destination, first_dilates, kernel_size, shape, border);
            }
            return;
        }
        Image first = repeated(source, first_dilates, iterations, kernel_size, shape, border);
        if (operation == MorphOperation::Erode || operation == MorphOperation::Dilate)
        {
            copyPixels(first, destination);
            return;
        }
        Image second = operation == MorphOperation::Gradient
                           ? repeated(source, false, iterations, kernel_size, shape, border)
                           : repeated(first, !first_dilates, iterations, kernel_size, shape, border);
        if (operation == MorphOperation::Open || operation == MorphOperation::Close)
        {
            copyPixels(second, destination);
            return;
        }
        const ConstImageView left = operation == MorphOperation::TopHat     ? source
                                    : operation == MorphOperation::Gradient ? first.view()
                                                                            : second.view();
        const ConstImageView right = operation == MorphOperation::BlackHat ? source : second.view();
        detail::dispatch(source.pixelType(),
                         [&]<typename T>() -> void
                         {
                             for (std::size_t y = 0; y < source.height(); ++y)
                             {
                                 const std::span<const T> a = left.row<T>(y);
                                 const std::span<const T> b = right.row<T>(y);
                                 std::span<T> output = destination.row<T>(y);
                                 for (std::size_t i = 0; i < a.size(); ++i)
                                 {
                                     output[i] = detail::cast<T>(static_cast<double>(a[i]) - b[i]);
                                 }
                             }
                         });
    }
    void morphology(ConstImageView source,
                    Image& destination,
                    MorphOperation operation,
                    std::size_t kernel_size,
                    MorphShape shape,
                    std::size_t iterations,
                    BorderMode border)
    {
        detail::writeImage(destination,
                           source.info(),
                           {source},
                           [&](ImageView output) -> void
                           { morphology(source, output, operation, kernel_size, shape, iterations, border); });
    }
    Image morphology(ConstImageView source,
                     MorphOperation operation,
                     std::size_t kernel_size,
                     MorphShape shape,
                     std::size_t iterations,
                     BorderMode border)
    {
        Image output;
        morphology(source, output, operation, kernel_size, shape, iterations, border);
        return output;
    }
    Image
    erode(ConstImageView source, std::size_t kernel_size, MorphShape shape, std::size_t iterations, BorderMode border)
    {
        return morphology(source, MorphOperation::Erode, kernel_size, shape, iterations, border);
    }
    void erode(ConstImageView source,
               ImageView destination,
               std::size_t kernel_size,
               MorphShape shape,
               std::size_t iterations,
               BorderMode border)
    {
        morphology(source, destination, MorphOperation::Erode, kernel_size, shape, iterations, border);
    }
    void erode(ConstImageView source,
               Image& destination,
               std::size_t kernel_size,
               MorphShape shape,
               std::size_t iterations,
               BorderMode border)
    {
        morphology(source, destination, MorphOperation::Erode, kernel_size, shape, iterations, border);
    }
    Image
    dilate(ConstImageView source, std::size_t kernel_size, MorphShape shape, std::size_t iterations, BorderMode border)
    {
        return morphology(source, MorphOperation::Dilate, kernel_size, shape, iterations, border);
    }
    void dilate(ConstImageView source,
                ImageView destination,
                std::size_t kernel_size,
                MorphShape shape,
                std::size_t iterations,
                BorderMode border)
    {
        morphology(source, destination, MorphOperation::Dilate, kernel_size, shape, iterations, border);
    }
    void dilate(ConstImageView source,
                Image& destination,
                std::size_t kernel_size,
                MorphShape shape,
                std::size_t iterations,
                BorderMode border)
    {
        morphology(source, destination, MorphOperation::Dilate, kernel_size, shape, iterations, border);
    }
} // namespace placv
