#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "common.h"
#include "cpu_features.h"
#include "image_ops.h"
#include "parallel_rows.h"

namespace plamatch::detail
{
    namespace
    {
        constexpr std::size_t maxRadius = 401; // 4 * max sigma + 1
        using FilterRow = void (*)(std::size_t, const float* const*, const float*, std::size_t, float*);

        void convolveRow(std::size_t width, const float* const* src, const float* kernel, std::size_t radius, float* dst)
        {
            for (std::size_t x = 0; x < width; ++x) dst[x] = kernel[0] * src[0][x];
            for (std::size_t k = 1; k <= radius; ++k)
            {
                const auto* a = src[2 * k - 1];
                const auto* b = src[2 * k];
                const auto weight = kernel[k];
                for (std::size_t x = 0; x < width; ++x) dst[x] += (a[x] + b[x]) * weight;
            }
        }

#if defined(PLAMATCH_X86_SIMD)
        PLAMATCH_AVX512 void convolveRow512(std::size_t width, const float* const* src, const float* kernel,
                                          std::size_t radius, float* dst)
        {
            std::size_t x = 0;
            // Four independent vectors hide add latency without reassociating
            // the taps or fusing multiplication and addition for a single pixel.
            const auto center = _mm512_set1_ps(kernel[0]);
            for (; x + 64 <= width; x += 64)
            {
                auto s0 = _mm512_mul_ps(center, _mm512_loadu_ps(src[0] + x));
                auto s1 = _mm512_mul_ps(center, _mm512_loadu_ps(src[0] + x + 16));
                auto s2 = _mm512_mul_ps(center, _mm512_loadu_ps(src[0] + x + 32));
                auto s3 = _mm512_mul_ps(center, _mm512_loadu_ps(src[0] + x + 48));
                for (std::size_t k = 1; k <= radius; ++k)
                {
                    const auto* a = src[2 * k - 1] + x;
                    const auto* b = src[2 * k] + x;
                    const auto weight = _mm512_set1_ps(kernel[k]);
                    const auto pair0 = _mm512_add_ps(_mm512_loadu_ps(a), _mm512_loadu_ps(b));
                    s0 = _mm512_add_ps(s0, _mm512_mul_ps(pair0, weight));
                    const auto pair1 = _mm512_add_ps(_mm512_loadu_ps(a + 16), _mm512_loadu_ps(b + 16));
                    s1 = _mm512_add_ps(s1, _mm512_mul_ps(pair1, weight));
                    const auto pair2 = _mm512_add_ps(_mm512_loadu_ps(a + 32), _mm512_loadu_ps(b + 32));
                    s2 = _mm512_add_ps(s2, _mm512_mul_ps(pair2, weight));
                    const auto pair3 = _mm512_add_ps(_mm512_loadu_ps(a + 48), _mm512_loadu_ps(b + 48));
                    s3 = _mm512_add_ps(s3, _mm512_mul_ps(pair3, weight));
                }
                _mm512_storeu_ps(dst + x, s0);
                _mm512_storeu_ps(dst + x + 16, s1);
                _mm512_storeu_ps(dst + x + 32, s2);
                _mm512_storeu_ps(dst + x + 48, s3);
            }
            for (; x < width; x += 16)
            {
                const auto mask = static_cast<__mmask16>((1U << std::min<std::size_t>(width - x, 16)) - 1);
                auto sum = _mm512_mul_ps(center, _mm512_maskz_loadu_ps(mask, src[0] + x));
                for (std::size_t k = 1; k <= radius; ++k)
                {
                    const auto left = _mm512_maskz_loadu_ps(mask, src[2 * k - 1] + x);
                    const auto right = _mm512_maskz_loadu_ps(mask, src[2 * k] + x);
                    sum = _mm512_add_ps(sum, _mm512_mul_ps(_mm512_add_ps(left, right), _mm512_set1_ps(kernel[k])));
                }
                _mm512_mask_storeu_ps(dst + x, mask, sum);
            }
        }
#endif
    } // namespace

    std::vector<float> gaussianKernel(double sigma)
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
        return kernel;
    }

    void gaussianBlurRows(GrayView image, std::span<const float> kernel, const ExecutionOptions& execution,
                          std::vector<float>& scratch, std::span<float> output, std::size_t firstRow)
    {
        if (image.width == 0 || image.height == 0 || kernel.empty() || kernel.size() > maxRadius + 1 ||
            image.gray.size() != checkedProduct(image.width, image.height) || output.empty() ||
            output.size() % image.width != 0 || firstRow > image.height ||
            output.size() / image.width > image.height - firstRow)
            throw std::invalid_argument("invalid Gaussian layer dimensions or kernel");
        checkCancelled(execution);
        FilterRow convolve = convolveRow;
#if defined(PLAMATCH_X86_SIMD)
        if (cpuFeatures().avx512) convolve = convolveRow512;
#endif
        const std::size_t cap = output.size() >= 4 * 1024 * 1024 ? 24 : 16;
        const std::size_t w = image.width, h = image.height, r = kernel.size() - 1;
        const auto rows = std::min(h, 2 * r + 1);
        const auto count = output.size() / w;
        const auto workers = std::max<std::size_t>(1,
            std::min<std::size_t>({cap, std::thread::hardware_concurrency(),
                                     output.size() / scaleSpaceGrain, count / (4 * r + 6)}));
        const auto stride = (rows + 1) * w + 2 * r;
        if (scratch.size() < stride * workers)
        {
            // Old ring contents are dead between layers. Do not copy them if
            // this level needs a larger allocation.
            if (scratch.capacity() < stride * workers) scratch.clear();
            scratch.resize(stride * workers);
        }
        // Each stripe has its own halo. A ring row is overwritten only after the
        // last vertical tap that needs it.
        parallelRows(count, workers, [&](std::size_t worker, std::size_t begin, std::size_t end)
        {
            begin += firstRow;
            end += firstRow;
            auto* ring = scratch.data() + worker * stride;
            auto* padded = ring + rows * w;
            const auto row = [=](std::size_t y) { return ring + (y % rows) * w; };
            // Common HCT radii are 5, 7, 8 and 10. The stack space also covers
            // the largest valid Gaussian radius (sigma = 100).
            const float* horizontal[2 * maxRadius + 1];
            const float* vertical[2 * maxRadius + 1];
            horizontal[0] = padded + r;
            for (std::size_t k = 1; k <= r; ++k)
            {
                horizontal[2 * k - 1] = padded + r - k;
                horizontal[2 * k] = padded + r + k;
            }
            auto next = begin < r ? 0 : begin - r;
            for (auto y = begin; y < end; ++y)
            {
                checkCancelled(execution);
                for (; next <= std::min(h - 1, y + r); ++next)
                {
                    const auto* src = image.gray.data() + next * w;
                    std::fill_n(padded, r, src[0]);
                    std::copy_n(src, w, padded + r);
                    std::fill_n(padded + r + w, r, src[w - 1]);
                    convolve(w, horizontal, kernel.data(), r, row(next));
                }
                vertical[0] = row(y);
                for (std::size_t k = 1; k <= r; ++k)
                {
                    vertical[2 * k - 1] = row(y < k ? 0 : y - k);
                    vertical[2 * k] = row(std::min(h - 1, y + k));
                }
                convolve(w, vertical, kernel.data(), r, output.data() + (y - firstRow) * w);
            }
        });
    }

    GrayImage gaussianBlur(const GrayImage& image, double sigma, const ExecutionOptions& execution,
                           std::vector<float>* scratch)
    {
        const auto kernel = gaussianKernel(sigma);
        const int radius = static_cast<int>(kernel.size()) - 1;
        if (scratch)
        {
            GrayImage blurred{image.width, image.height, std::vector<float>(image.gray.size())};
            gaussianBlurRows(image, kernel, execution, *scratch, blurred.gray);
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
