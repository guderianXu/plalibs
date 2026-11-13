#include "output.h"

#include <bit>
#include <cfenv>

namespace placv
{
    namespace
    {
        bool meanFloatRange(ConstImageView source, std::size_t kernel_size, double& maximum)
        {
            unsigned minimum_exponent = 255;
            unsigned maximum_exponent = 0;
            std::uint32_t maximum_bits = 0;
            const unsigned sum_bits =
                static_cast<unsigned>(std::bit_width(kernel_size * kernel_size + kernel_size - 1));
            const unsigned allowed_span = 29U - sum_bits;
            for (std::size_t y = 0; y < source.height(); ++y)
            {
                for (const float value : source.row<float>(y))
                {
                    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value) & 0x7FFFFFFFU;
                    const unsigned exponent = bits >> 23;
                    // Extreme finite values also use convolution, avoiding dense overflow-boundary fallbacks.
                    if (bits >= 0x7F7FFFFFU)
                    {
                        return false;
                    }
                    if (bits != 0)
                    {
                        minimum_exponent = std::min(minimum_exponent, exponent);
                        maximum_exponent = std::max(maximum_exponent, exponent);
                        maximum_bits = std::max(maximum_bits, bits);
                    }
                }
                if (minimum_exponent != 255 && maximum_exponent - minimum_exponent > allowed_span)
                {
                    return false;
                }
            }
            maximum = static_cast<double>(std::bit_cast<float>(maximum_bits));
            return true;
        }

        template <typename T>
        void meanRow(ConstImageView source, std::size_t y, std::size_t kernel_size, BorderMode border,
                     std::span<double> output)
        {
            const ImageInfo& info = source.info();
            const std::span<const T> input = source.row<T>(y);
            const std::ptrdiff_t radius = static_cast<std::ptrdiff_t>(kernel_size / 2);
            std::fill(output.begin(), output.begin() + info.bands, 0.0);
            for (std::size_t k = 0; k < kernel_size; ++k)
            {
                const std::size_t sx =
                    detail::borderIndex(0, static_cast<std::ptrdiff_t>(k) - radius, info.width, border);
                for (std::size_t c = 0; c < info.bands; ++c)
                {
                    output[c] += static_cast<double>(input[sx * info.bands + c]);
                }
            }
            for (std::size_t x = 1; x < info.width; ++x)
            {
                const std::size_t left = detail::borderIndex(x - 1, -radius, info.width, border) * info.bands;
                const std::size_t right = detail::borderIndex(x - 1, radius + 1, info.width, border) * info.bands;
                for (std::size_t c = 0; c < info.bands; ++c)
                {
                    const double previous = output[(x - 1) * info.bands + c];
                    output[x * info.bands + c] = (previous - static_cast<double>(input[left + c])) +
                                                static_cast<double>(input[right + c]);
                }
            }
        }

        float meanReferenceSample(ConstImageView source, std::size_t x, std::size_t y, std::size_t c,
                                  std::size_t kernel_size, BorderMode border)
        {
            const double weight = 1.0 / static_cast<double>(kernel_size);
            const std::ptrdiff_t radius = static_cast<std::ptrdiff_t>(kernel_size / 2);
            double result = 0.0;
            for (std::size_t ky = 0; ky < kernel_size; ++ky)
            {
                const std::size_t sy =
                    detail::borderIndex(y, static_cast<std::ptrdiff_t>(ky) - radius, source.height(), border);
                const std::span<const float> row = source.row<float>(sy);
                double horizontal = 0.0;
                for (std::size_t kx = 0; kx < kernel_size; ++kx)
                {
                    const std::size_t sx =
                        detail::borderIndex(x, static_cast<std::ptrdiff_t>(kx) - radius, source.width(), border);
                    horizontal += weight * static_cast<double>(row[sx * source.bands() + c]);
                }
                result += weight * horizontal;
            }
            return detail::cast<float>(result);
        }

        template <typename T>
        std::span<const double> meanCachedRow(ConstImageView source, std::size_t kernel_size, BorderMode border,
                                             std::span<double> cache, std::span<std::size_t> keys, std::size_t sy)
        {
            const std::size_t row_size = source.width() * source.bands();
            const std::size_t slot = sy % keys.size();
            const std::span<double> row(cache.data() + slot * row_size, row_size);
            if (keys[slot] != sy)
            {
                meanRow<T>(source, sy, kernel_size, border, row);
                keys[slot] = sy;
            }
            return row;
        }

        void meanWeightedRow(std::span<const float> input, std::span<double> output, const ImageInfo& info,
                             std::size_t kernel_size, double weight, BorderMode border)
        {
            std::fill(output.begin(), output.end(), 0.0);
            const std::ptrdiff_t radius = static_cast<std::ptrdiff_t>(kernel_size / 2);
            for (std::size_t k = 0; k < kernel_size; ++k)
            {
                const std::ptrdiff_t offset = static_cast<std::ptrdiff_t>(k) - radius;
                const std::size_t distance = static_cast<std::size_t>(offset < 0 ? -offset : offset);
                const std::size_t begin = offset < 0 ? std::min(distance, info.width) : 0;
                const std::size_t end = offset > 0 ? info.width - std::min(distance, info.width) : info.width;
                for (std::size_t x = 0; x < begin; ++x)
                {
                    const std::size_t sx = detail::borderIndex(x, offset, info.width, border) * info.bands;
                    for (std::size_t c = 0; c < info.bands; ++c)
                    {
                        output[x * info.bands + c] += weight * static_cast<double>(input[sx + c]);
                    }
                }
                if (begin < end)
                {
                    const std::size_t source_begin = offset < 0 ? begin - distance : begin + distance;
                    const float* samples = input.data() + source_begin * info.bands;
                    double* target = output.data() + begin * info.bands;
                    const std::size_t count = (end - begin) * info.bands;
                    for (std::size_t i = 0; i < count; ++i)
                    {
                        target[i] += weight * static_cast<double>(samples[i]);
                    }
                }
                for (std::size_t x = end; x < info.width; ++x)
                {
                    const std::size_t sx = detail::borderIndex(x, offset, info.width, border) * info.bands;
                    for (std::size_t c = 0; c < info.bands; ++c)
                    {
                        output[x * info.bands + c] += weight * static_cast<double>(input[sx + c]);
                    }
                }
            }
        }

        void meanWeightedRemainder(ConstImageView source, ImageView destination, std::size_t kernel_size,
                                   BorderMode border, std::size_t first_y, std::span<double> cache,
                                   std::span<std::size_t> keys, std::span<double> accumulation)
        {
            // Keep the original convolution and conversion, using the fast path's workspace.
            const ImageInfo& info = source.info();
            const double weight = 1.0 / static_cast<double>(kernel_size);
            const std::ptrdiff_t radius = static_cast<std::ptrdiff_t>(kernel_size / 2);
            std::fill(keys.begin(), keys.end(), info.height);
            for (std::size_t y = first_y; y < info.height; ++y)
            {
                std::fill(accumulation.begin(), accumulation.end(), 0.0);
                for (std::size_t k = 0; k < kernel_size; ++k)
                {
                    const std::size_t sy =
                        detail::borderIndex(y, static_cast<std::ptrdiff_t>(k) - radius, info.height, border);
                    const std::size_t slot = sy % keys.size();
                    const std::span<double> row(cache.data() + slot * accumulation.size(), accumulation.size());
                    if (keys[slot] != sy)
                    {
                        meanWeightedRow(source.row<float>(sy), row, info, kernel_size, weight, border);
                        keys[slot] = sy;
                    }
                    for (std::size_t i = 0; i < accumulation.size(); ++i)
                    {
                        accumulation[i] += weight * row[i];
                    }
                }
                const std::span<float> output = destination.row<float>(y);
                for (std::size_t i = 0; i < accumulation.size(); ++i)
                {
                    output[i] = detail::cast<float>(accumulation[i]);
                }
            }
        }

        template <typename T>
        void meanRunningRows(ConstImageView source, ImageView destination, std::size_t kernel_size,
                             BorderMode border, double maximum)
        {
            const ImageInfo& info = source.info();
            const std::size_t cache_count = std::min(info.height, kernel_size);
            ImageInfo cache_info = info;
            cache_info.height = cache_count;
            cache_info.pixelType = PixelType::Float64;
            cache_info.validate();
            const std::size_t row_size = info.width * info.bands;
            std::vector<double> cache(cache_info.sampleCount());
            std::vector<std::size_t> keys(cache_count, info.height);
            std::vector<double> sum(row_size, 0.0);
            const std::ptrdiff_t radius = static_cast<std::ptrdiff_t>(kernel_size / 2);
            const double divisor = static_cast<double>(kernel_size * kernel_size);
            const double error =
                8.0 * static_cast<double>(kernel_size + 2) * std::numeric_limits<double>::epsilon() * maximum;
            for (std::size_t k = 0; k < kernel_size; ++k)
            {
                const std::size_t sy =
                    detail::borderIndex(0, static_cast<std::ptrdiff_t>(k) - radius, info.height, border);
                const std::span<const double> row = meanCachedRow<T>(source, kernel_size, border, cache, keys, sy);
                for (std::size_t i = 0; i < row_size; ++i)
                {
                    sum[i] += row[i];
                }
            }
            for (std::size_t y = 0; y < info.height; ++y)
            {
                const std::span<T> output = destination.row<T>(y);
                std::size_t ambiguous = 0;
                for (std::size_t i = 0; i < row_size; ++i)
                {
                    const double value = sum[i] / divisor;
                    if constexpr (std::is_same_v<T, float>)
                    {
                        const float lower = detail::cast<float>(value - error);
                        const float upper = detail::cast<float>(value + error);
                        if (std::bit_cast<std::uint32_t>(lower) == std::bit_cast<std::uint32_t>(upper))
                        {
                            output[i] = lower;
                        }
                        else
                        {
                            if (++ambiguous > row_size / kernel_size)
                            {
                                // Bound scalar O(K*K) recomputation to O(W*B*K) per row.
                                meanWeightedRemainder(
                                    source, destination, kernel_size, border, y, cache, keys, sum);
                                return;
                            }
                            output[i] =
                                meanReferenceSample(source, i / info.bands, y, i % info.bands, kernel_size, border);
                        }
                    }
                    else
                    {
                        output[i] = detail::cast<T>(value);
                    }
                }
                if (y + 1 < info.height)
                {
                    // Subtract before fetching the incoming row: both can share a cache slot.
                    const std::size_t outgoing_y = detail::borderIndex(y, -radius, info.height, border);
                    const std::span<const double> outgoing =
                        meanCachedRow<T>(source, kernel_size, border, cache, keys, outgoing_y);
                    for (std::size_t i = 0; i < row_size; ++i)
                    {
                        sum[i] -= outgoing[i];
                    }
                    const std::size_t incoming_y = detail::borderIndex(y, radius + 1, info.height, border);
                    const std::span<const double> incoming =
                        meanCachedRow<T>(source, kernel_size, border, cache, keys, incoming_y);
                    for (std::size_t i = 0; i < row_size; ++i)
                    {
                        sum[i] += incoming[i];
                    }
                }
            }
        }
    } // namespace

    bool detail::meanRunningFilter(ConstImageView source, ImageView destination, std::size_t kernel_size, BorderMode border)
    {
        if (kernel_size < 15 || kernel_size > 31 || source.info().pixelType == PixelType::Float64 ||
            std::fegetround() != FE_TONEAREST)
        {
            return false;
        }
        double maximum = 0.0;
        if (source.info().pixelType == PixelType::Float32 &&
            (kernel_size < 25 || !meanFloatRange(source, kernel_size, maximum)))
        {
            return false;
        }
        // Unweighted sums and updates are exact: integer intermediates use < 43 bits;
        // Float32's common binary grid uses at most 53 bits after the range check.
        // The original weighted two-pass result differs from the exact mean by less
        // than 8*(K+2)*epsilon*M. For integers K<=31 this is below the half-integer
        // gap 1/(2*K*K), even at UInt32's limit. For floats certify both interval
        // endpoints round to identical bits, otherwise retain the original order.
        detail::dispatch(source.info().pixelType,
                         [&]<typename T>() -> void
                         {
                             if constexpr (!std::is_same_v<T, double>)
                             {
                                 meanRunningRows<T>(source, destination, kernel_size, border, maximum);
                             }
                         });
        return true;
    }
} // namespace placv
