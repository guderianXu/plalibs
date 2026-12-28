#pragma once

#include "../cpu_features.h"

#if defined(PLAMATCH_X86_SIMD)
namespace plamatch::detail::jpeg
{
    // Same as clamp(lround(value), 0, 255), including positive half ties.
    // Adding 0.5 before truncating can round a value just below a tie up to it.
    PLAMATCH_AVX512_INLINE __m256i roundedSamples(__m512d value)
    {
        value = _mm512_max_pd(_mm512_setzero_pd(), _mm512_min_pd(value, _mm512_set1_pd(255)));
        const auto whole = _mm512_floor_pd(value);
        const auto up = _mm512_cmp_pd_mask(value, _mm512_add_pd(whole, _mm512_set1_pd(0.5)), _CMP_GE_OQ);
        return _mm512_cvttpd_epi32(_mm512_mask_add_pd(whole, up, whole, _mm512_set1_pd(1)));
    }
} // namespace plamatch::detail::jpeg
#endif
