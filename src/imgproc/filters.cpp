#include "output.h"

namespace placv
{
    namespace
    {
        template <bool Horizontal, typename T>
        double sobelSample(
            const T* top, const T* middle, const T* bottom, std::size_t left, std::size_t center, std::size_t right)
        {
            // Keep the original row-major summation order, including for NaN/Inf.
            // Zero-weight samples are deliberately never read.
            double value = 0.0;
            if constexpr (Horizontal)
            {
                value += -1.0 * static_cast<double>(top[left]);
                value += static_cast<double>(top[right]);
                value += -2.0 * static_cast<double>(middle[left]);
                value += 2.0 * static_cast<double>(middle[right]);
                value += -1.0 * static_cast<double>(bottom[left]);
                value += static_cast<double>(bottom[right]);
            }
            else
            {
                value += -1.0 * static_cast<double>(top[left]);
                value += -2.0 * static_cast<double>(top[center]);
                value += -1.0 * static_cast<double>(top[right]);
                value += static_cast<double>(bottom[left]);
                value += 2.0 * static_cast<double>(bottom[center]);
                value += static_cast<double>(bottom[right]);
            }
            return value;
        }

        template <bool Horizontal, typename S, typename D>
        void sobelRows(ConstImageView source, ImageView destination, double scale, double delta, BorderMode border)
        {
            const auto& info = source.info();
            const auto bands = info.bands;
            const auto last_pixel = (info.width - 1) * bands;
            const auto first_left = detail::borderIndex(0, -1, info.width, border) * bands;
            const auto first_right = detail::borderIndex(0, 1, info.width, border) * bands;
            const auto last_left = detail::borderIndex(info.width - 1, -1, info.width, border) * bands;
            const auto last_right = detail::borderIndex(info.width - 1, 1, info.width, border) * bands;
            for (std::size_t y = 0; y < info.height; ++y)
            {
                const auto* top = source.row<S>(detail::borderIndex(y, -1, info.height, border)).data();
                const auto* middle = source.row<S>(y).data();
                const auto* bottom = source.row<S>(detail::borderIndex(y, 1, info.height, border)).data();
                auto* output = destination.row<D>(y).data();
                const auto sample = [&](std::size_t left, std::size_t center, std::size_t right)
                {
                    return detail::cast<D>(sobelSample<Horizontal>(top, middle, bottom, left, center, right) * scale +
                                           delta);
                };
                for (std::size_t c = 0; c < bands; ++c)
                {
                    output[c] = sample(first_left + c, c, first_right + c);
                }
                for (std::size_t i = bands; i < last_pixel; ++i)
                {
                    output[i] = sample(i - bands, i, i + bands);
                }
                if (info.width > 1)
                {
                    for (std::size_t c = 0; c < bands; ++c)
                    {
                        output[last_pixel + c] = sample(last_left + c, last_pixel + c, last_right + c);
                    }
                }
            }
        }

        void validateGaussian(std::size_t size, double sigma)
        {
            detail::finite(sigma);
            if (size == 0 || size % 2 == 0 ||
                size > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) || sigma <= 0.0)
            {
                throw ArgumentError("Gaussian kernel must be positive odd-sized with sigma > 0");
            }
        }

        void validateSobel(unsigned dx, unsigned dy, PixelType type, double scale, double delta, BorderMode border)
        {
            detail::validateBorder(border);
            detail::finite(scale);
            detail::finite(delta);
            if (!((dx == 1 && dy == 0) || (dx == 0 && dy == 1)) ||
                (type != PixelType::Float32 && type != PixelType::Float64))
            {
                throw ArgumentError("Sobel requires first x/y derivative and Float32/Float64 output");
            }
        }

        std::vector<double> gaussianKernel(std::size_t size, double sigma)
        {
            validateGaussian(size, sigma);
            std::vector<double> kernel(size);
            const auto radius = static_cast<std::ptrdiff_t>(size / 2);
            double sum = 0.0;
            for (std::size_t i = 0; i < size; ++i)
            {
                const double distance = static_cast<double>(static_cast<std::ptrdiff_t>(i) - radius) / sigma;
                kernel[i] = std::exp(-.5 * distance * distance);
                sum += kernel[i];
            }
            for (auto& value : kernel)
            {
                value /= sum;
            }
            return kernel;
        }

        template <typename T>
        void gaussianRow(std::span<const T> row,
                         std::span<double> output,
                         const ImageInfo& info,
                         std::span<const double> kernel,
                         BorderMode border)
        {
            std::fill(output.begin(), output.end(), 0.0);
            const auto radius = static_cast<std::ptrdiff_t>(kernel.size() / 2);
            for (std::size_t k = 0; k < kernel.size(); ++k)
            {
                const auto weight = kernel[k];
                if (weight == 0.0)
                {
                    continue;
                }
                const auto offset = static_cast<std::ptrdiff_t>(k) - radius;
                const auto distance = static_cast<std::size_t>(offset < 0 ? -offset : offset);
                const auto begin = offset < 0 ? std::min(distance, info.width) : 0;
                const auto end = offset > 0 ? info.width - std::min(distance, info.width) : info.width;
                const auto edge = [&](std::size_t x)
                {
                    const auto sx = detail::borderIndex(x, offset, info.width, border) * info.bands;
                    const auto dx = x * info.bands;
                    for (std::size_t c = 0; c < info.bands; ++c)
                    {
                        output[dx + c] += weight * row[sx + c];
                    }
                };
                for (std::size_t x = 0; x < begin; ++x)
                {
                    edge(x);
                }
                if (begin < end)
                {
                    const auto source_begin = offset < 0 ? begin - distance : begin + distance;
                    const auto* input = row.data() + source_begin * info.bands;
                    auto* target = output.data() + begin * info.bands;
                    const auto count = (end - begin) * info.bands;
                    for (std::size_t i = 0; i < count; ++i)
                    {
                        target[i] += weight * input[i];
                    }
                }
                for (std::size_t x = end; x < info.width; ++x)
                {
                    edge(x);
                }
            }
        }

        template <typename T>
        void
        gaussianRows(ConstImageView source, ImageView destination, std::span<const double> kernel, BorderMode border)
        {
            const auto& info = source.info();
            const auto cache_count = std::min(info.height, kernel.size());
            auto cache_info = info;
            cache_info.height = cache_count;
            cache_info.pixelType = PixelType::Float64;
            cache_info.validate();
            const auto row_size = info.width * info.bands;
            // A ring keyed by source-row index retains the horizontal convolution.
            // Reflect101 and Replicate only use a contiguous source interval <= K.
            std::vector<double> cache(cache_info.sampleCount());
            std::vector<std::size_t> cached_rows(cache_count, info.height);
            std::vector<double> accumulation(row_size);
            const auto radius = static_cast<std::ptrdiff_t>(kernel.size() / 2);
            for (std::size_t y = 0; y < info.height; ++y)
            {
                std::fill(accumulation.begin(), accumulation.end(), 0.0);
                for (std::size_t k = 0; k < kernel.size(); ++k)
                {
                    const auto weight = kernel[k];
                    if (weight == 0.0)
                    {
                        continue;
                    }
                    const auto sy =
                        detail::borderIndex(y, static_cast<std::ptrdiff_t>(k) - radius, info.height, border);
                    const auto slot = sy % cache_count;
                    auto row = std::span<double>(cache.data() + slot * row_size, row_size);
                    if (cached_rows[slot] != sy)
                    {
                        gaussianRow(source.row<T>(sy), row, info, kernel, border);
                        cached_rows[slot] = sy;
                    }
                    for (std::size_t i = 0; i < row_size; ++i)
                    {
                        accumulation[i] += weight * row[i];
                    }
                }
                auto output = destination.row<T>(y);
                for (std::size_t i = 0; i < row_size; ++i)
                {
                    output[i] = detail::cast<T>(accumulation[i]);
                }
            }
        }
    } // namespace

    void detail::separableFilter(ConstImageView source,
                                 ImageView destination,
                                 std::span<const double> kernel,
                                 BorderMode border)
    {
        detail::validate(source);
        detail::validateBorder(border);
        detail::validateDestination(destination, source.info());
        detail::disjoint(source, destination);
        detail::dispatch(source.info().pixelType,
                         [&]<typename T>() -> void { gaussianRows<T>(source, destination, kernel, border); });
    }

    Image gaussianBlur(ConstImageView source, std::size_t kernel_size, double sigma, BorderMode border)
    {
        detail::validate(source);
        detail::validateBorder(border);
        validateGaussian(kernel_size, sigma);
        Image output(source.info());
        gaussianBlur(source, output.view(), kernel_size, sigma, border);
        return output;
    }

    void
    gaussianBlur(ConstImageView source, ImageView destination, std::size_t kernel_size, double sigma, BorderMode border)
    {
        detail::validate(source);
        detail::validateBorder(border);
        detail::validateDestination(destination, source.info());
        detail::disjoint(source, destination);
        const auto kernel = gaussianKernel(kernel_size, sigma);
        detail::dispatch(source.info().pixelType,
                         [&]<typename T>() { gaussianRows<T>(source, destination, kernel, border); });
    }

    Image sobel(ConstImageView source, unsigned dx, unsigned dy, const SobelOptions& options)
    {
        detail::validate(source);
        const PixelType type = options.outputType.value_or(PixelType::Float32);
        validateSobel(dx, dy, type, options.scale, options.delta, options.border);
        ImageInfo info = source.info();
        info.pixelType = type;
        info.colorModel = ColorModel::Unspecified;
        Image output(info);
        sobel(source, output.view(), dx, dy, options);
        return output;
    }

    void sobel(ConstImageView source, ImageView destination, unsigned dx, unsigned dy, const SobelOptions& options)
    {
        detail::validate(source);
        const PixelType type = destination.info().pixelType;
        if (options.outputType && *options.outputType != type)
        {
            throw ArgumentError("Sobel outputType must match destination view type");
        }
        validateSobel(dx, dy, type, options.scale, options.delta, options.border);
        ImageInfo info = source.info();
        info.pixelType = type;
        info.colorModel = ColorModel::Unspecified;
        detail::validateDestination(destination, info);
        detail::disjoint(source, destination);
        detail::dispatch(
            source.info().pixelType,
            [&]<typename S>()
            {
                if (type == PixelType::Float32)
                {
                    if (dx == 1)
                    {
                        sobelRows<true, S, float>(source, destination, options.scale, options.delta, options.border);
                    }
                    else
                    {
                        sobelRows<false, S, float>(source, destination, options.scale, options.delta, options.border);
                    }
                }
                else if (dx == 1)
                {
                    sobelRows<true, S, double>(source, destination, options.scale, options.delta, options.border);
                }
                else
                {
                    sobelRows<false, S, double>(source, destination, options.scale, options.delta, options.border);
                }
            });
    }
} // namespace placv
