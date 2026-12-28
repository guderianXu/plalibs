#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "cpu_features.h"

#if defined(PLAMATCH_X86_SIMD)
namespace plamatch::detail
{
    struct StreamFence
    {
        bool active;
        ~StreamFence() { if (active) _mm_sfence(); }
    };

    template<bool Stream>
    PLAMATCH_AVX512 void convolveRow512(std::size_t width, const float* const* src, const float* kernel,
                                      std::size_t radius, float* dst)
    {
        std::size_t x = 0;
        if constexpr (Stream)
        {
            // Stream only complete cache lines. Rows and partial bands can
            // start at any float alignment, including at odd image widths.
            const auto offset = reinterpret_cast<std::uintptr_t>(dst) & 63;
            x = std::min(width, ((64 - offset) & 63) / sizeof(float));
            if (x) convolveRow512<false>(x, src, kernel, radius, dst);
        }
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
            if constexpr (Stream)
            {
                _mm512_stream_ps(dst + x, s0);
                _mm512_stream_ps(dst + x + 16, s1);
                _mm512_stream_ps(dst + x + 32, s2);
                _mm512_stream_ps(dst + x + 48, s3);
            }
            else
            {
                _mm512_storeu_ps(dst + x, s0);
                _mm512_storeu_ps(dst + x + 16, s1);
                _mm512_storeu_ps(dst + x + 32, s2);
                _mm512_storeu_ps(dst + x + 48, s3);
            }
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
} // namespace plamatch::detail
#endif
