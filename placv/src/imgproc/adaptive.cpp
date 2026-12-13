#include "output.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace placv::detail
{
    namespace
    {
        template <typename T>
        void adaptiveRows(ConstImageView source, ImageView destination, std::span<const double> kernel,
                          double offset, double maximum, ThresholdMode mode)
        {
            const ImageInfo& info = source.info();
            const std::size_t cache_count = std::min(info.height, kernel.size());
            ImageInfo cache_info = info;
            cache_info.height = cache_count;
            cache_info.pixelType = PixelType::Float64;
            cache_info.validate();
            std::vector<double> cache(cache_info.sampleCount());
            std::vector<std::size_t> keys(cache_count, info.height);
            std::vector<double> sum(info.width);
            const std::ptrdiff_t radius = static_cast<std::ptrdiff_t>(kernel.size() / 2);
            const T high = detail::cast<T>(maximum);
            for (std::size_t y = 0; y < info.height; ++y)
            {
                std::fill(sum.begin(), sum.end(), 0.0);
                for (std::size_t k = 0; k < kernel.size(); ++k)
                {
                    const double weight = kernel[k];
                    if (weight == 0.0)
                    {
                        continue;
                    }
                    const std::size_t sy = detail::borderIndex(
                        y, static_cast<std::ptrdiff_t>(k) - radius, info.height, BorderMode::Replicate);
                    const std::size_t slot = sy % cache_count;
                    const std::span<double> row(cache.data() + slot * info.width, info.width);
                    if (keys[slot] != sy)
                    {
                        const std::span<const T> input = source.row<T>(sy);
                        std::fill(row.begin(), row.end(), 0.0);
                        for (std::size_t j = 0; j < kernel.size(); ++j)
                        {
                            const double horizontal_weight = kernel[j];
                            if (horizontal_weight == 0.0)
                            {
                                continue;
                            }
                            const std::ptrdiff_t dx = static_cast<std::ptrdiff_t>(j) - radius;
                            const std::size_t distance = static_cast<std::size_t>(dx < 0 ? -dx : dx);
                            const std::size_t begin = dx < 0 ? std::min(distance, info.width) : 0;
                            const std::size_t end = dx > 0 ? info.width - std::min(distance, info.width) : info.width;
                            for (std::size_t x = 0; x < begin; ++x)
                            {
                                row[x] += horizontal_weight * static_cast<double>(input[0]);
                            }
                            if (begin < end)
                            {
                                const std::size_t first = dx < 0 ? begin - distance : begin + distance;
                                for (std::size_t i = 0; i < end - begin; ++i)
                                {
                                    row[begin + i] += horizontal_weight * static_cast<double>(input[first + i]);
                                }
                            }
                            for (std::size_t x = end; x < info.width; ++x)
                            {
                                row[x] += horizontal_weight * static_cast<double>(input[info.width - 1]);
                            }
                        }
                        keys[slot] = sy;
                    }
                    for (std::size_t x = 0; x < info.width; ++x)
                    {
                        sum[x] += weight * row[x];
                    }
                }
                const std::span<const T> input = source.row<T>(y);
                const std::span<T> output = destination.row<T>(y);
                for (std::size_t x = 0; x < info.width; ++x)
                {
                    const bool greater = static_cast<double>(input[x]) > sum[x] - offset;
                    output[x] = (greater == (mode == ThresholdMode::Binary)) ? high : T{};
                }
            }
        }
    } // namespace

    void adaptiveFilter(ConstImageView source, ImageView destination, std::size_t block_size,
                        double offset, AdaptiveMethod method, double maximum, ThresholdMode mode)
    {
        // Match the old Float64 convert -> separable filter -> comparison order exactly.
        std::vector<double> kernel(block_size, 1.0 / static_cast<double>(block_size));
        if (method == AdaptiveMethod::Gaussian)
        {
            const double sigma = .3 * ((static_cast<double>(block_size) - 1) * .5 - 1) + .8;
            const std::ptrdiff_t radius = static_cast<std::ptrdiff_t>(block_size / 2);
            double sum = 0.0;
            for (std::size_t i = 0; i < block_size; ++i)
            {
                const double distance = static_cast<double>(static_cast<std::ptrdiff_t>(i) - radius) / sigma;
                kernel[i] = std::exp(-.5 * distance * distance);
                sum += kernel[i];
            }
            for (double& weight : kernel)
            {
                weight /= sum;
            }
        }
        if (source.pixelType() == PixelType::UInt8)
        {
            adaptiveRows<std::uint8_t>(source, destination, kernel, offset, maximum, mode);
        }
        else
        {
            adaptiveRows<std::uint16_t>(source, destination, kernel, offset, maximum, mode);
        }
    }
} // namespace placv::detail
