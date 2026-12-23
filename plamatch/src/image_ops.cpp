#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "common.h"
#include "image_ops.h"

namespace plamatch::detail
{
    GrayImage gaussianBlur(const GrayImage& image, double sigma, const ExecutionOptions& execution,
                           std::vector<float>* scratch)
    {
        if (!std::isfinite(sigma) || sigma <= 0 || sigma > 100)
        {
            throw std::invalid_argument("Gaussian sigma must be in (0,100]");
        }
        const int radius = static_cast<int>(4 * sigma + 1);
        std::vector<float> kernel(static_cast<std::size_t>(radius + 1));
        double sum = -1;
        const float sigma_squared = static_cast<float>(sigma * sigma);
        for (int i = 0; i <= radius; ++i)
        {
            kernel[static_cast<std::size_t>(i)] = static_cast<float>(std::exp(-0.5 * i * i / sigma_squared));
            sum += static_cast<double>(kernel[static_cast<std::size_t>(i)] * 2);
        }
        for (float& value : kernel)
        {
            value = static_cast<float>(value / sum);
        }
        if (scratch)
        {
            // Traverse contiguous rows for each kernel tap. Keep the scalar summation order per pixel.
            const auto w = image.width, h = image.height, r = std::size_t(radius);
            scratch->resize(image.gray.size() + w + 2 * r);
            auto* temp = scratch->data();
            auto* padded = temp + image.gray.size();
            const auto accumulate = [w](float* dst, const float* left, const float* right, float weight)
            {
                for (std::size_t x = 0; x < w; ++x)
                    dst[x] += (left[x] + right[x]) * weight;
            };
            for (std::size_t y = 0; y < h; ++y)
            {
                checkCancelled(execution);
                const auto* src = image.gray.data() + y * w;
                std::fill_n(padded, r, src[0]);
                std::copy_n(src, w, padded + r);
                std::fill_n(padded + r + w, r, src[w - 1]);
                auto* dst = temp + y * w;
                for (std::size_t x = 0; x < w; ++x)
                    dst[x] = kernel[0] * src[x];
                for (std::size_t k = 1; k <= r; ++k)
                    accumulate(dst, padded + r - k, padded + r + k, kernel[k]);
            }
            GrayImage blurred{w, h, std::vector<float>(image.gray.size())};
            for (std::size_t y = 0; y < h; ++y)
            {
                checkCancelled(execution);
                auto* dst = blurred.gray.data() + y * w;
                for (std::size_t x = 0; x < w; ++x)
                    dst[x] = kernel[0] * temp[y * w + x];
                for (std::size_t k = 1; k <= r; ++k)
                    accumulate(dst, temp + (y < k ? 0 : y - k) * w, temp + std::min(h - 1, y + k) * w, kernel[k]);
            }
            return blurred;
        }
        GrayImage temp{image.width, image.height, std::vector<float>(image.gray.size())};
        GrayImage result = temp;
        for (std::size_t y = 0; y < image.height; ++y)
        {
            checkCancelled(execution);
            for (std::size_t x = 0; x < image.width; ++x)
            {
                float value = kernel[0] * image.at(x, y);
                for (int k = 1; k <= radius; ++k)
                {
                    const auto left = x < static_cast<std::size_t>(k) ? 0 : x - k;
                    const auto right = std::min(image.width - 1, x + k);
                    value += (image.at(left, y) + image.at(right, y)) * kernel[static_cast<std::size_t>(k)];
                }
                temp.at(x, y) = value;
            }
        }
        for (std::size_t y = 0; y < image.height; ++y)
        {
            checkCancelled(execution);
            for (std::size_t x = 0; x < image.width; ++x)
            {
                float value = kernel[0] * temp.at(x, y);
                for (int k = 1; k <= radius; ++k)
                {
                    const auto top = y < static_cast<std::size_t>(k) ? 0 : y - k;
                    const auto bottom = std::min(image.height - 1, y + k);
                    value += (temp.at(x, top) + temp.at(x, bottom)) * kernel[static_cast<std::size_t>(k)];
                }
                result.at(x, y) = value;
            }
        }
        return result;
    }

    GrayImage decimate(const GrayImage& image, int factor)
    {
        if (factor <= 0)
        {
            throw std::invalid_argument("decimation factor must be positive");
        }
        GrayImage result;
        result.width = (image.width + static_cast<std::size_t>(factor) - 1) / factor;
        result.height = (image.height + static_cast<std::size_t>(factor) - 1) / factor;
        result.gray.resize(result.width * result.height);
        for (std::size_t y = 0; y < result.height; ++y)
        {
            for (std::size_t x = 0; x < result.width; ++x)
            {
                result.at(x, y) = image.at(x * factor, y * factor);
            }
        }
        return result;
    }

    GrayImage upsampleHighest(const GrayImage& image)
    {
        GrayImage result{2 * image.width - 1, 2 * image.height - 1, {}};
        result.gray.resize(checkedProduct(result.width, result.height));
        for (std::size_t y = 0; y < result.height; ++y)
        {
            for (std::size_t x = 0; x < result.width; ++x)
            {
                result.at(x, y) = sampleBilinear(image, x * 0.5, y * 0.5);
            }
        }
        return result;
    }

    float sampleBilinear(const GrayImage& image, double x, double y)
    {
        x = std::clamp(x, 0.0, static_cast<double>(image.width - 1));
        y = std::clamp(y, 0.0, static_cast<double>(image.height - 1));
        const auto x0 = static_cast<std::size_t>(x), y0 = static_cast<std::size_t>(y);
        const auto x1 = std::min(x0 + 1, image.width - 1), y1 = std::min(y0 + 1, image.height - 1);
        const float fx = static_cast<float>(x - x0), fy = static_cast<float>(y - y0);
        return (1 - fy) * ((1 - fx) * image.at(x0, y0) + fx * image.at(x1, y0)) +
               fy * ((1 - fx) * image.at(x0, y1) + fx * image.at(x1, y1));
    }
} // namespace plamatch::detail
