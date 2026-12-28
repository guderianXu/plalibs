#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

#include "jpeg.h"
#include "jpeg_simd.h"

namespace plamatch::detail::jpeg
{
    namespace
    {
        using Matrix = std::array<std::array<double, 8>, 8>;

        // Frequency first, so that a row spans all eight spatial samples.
        const Matrix& cosineBasis()
        {
            alignas(64) static const Matrix table = []
            {
                Matrix result{};
                for (unsigned u = 0; u < 8; ++u)
                    for (unsigned x = 0; x < 8; ++x)
                        result[u][x] =
                            0.5 * (u == 0 ? std::sqrt(0.5) : 1.0) * std::cos((2.0 * x + 1) * u * std::numbers::pi / 16.0);
                return result;
            }();
            return table;
        }

        void inverse(const Block& block, const Quantizers& quant, std::uint8_t* dst, std::size_t stride)
        {
            const auto& basis = cosineBasis();
            Matrix temp{};
            for (unsigned i = 0; i < 64; ++i)
            {
                if (!block[i]) continue;
                for (unsigned y = 0; y < 8; ++y)
                    temp[i % 8][y] += basis[i / 8][y] * block[i] * quant[i];
            }
            for (unsigned y = 0; y < 8; ++y)
            {
                double values[8];
                std::fill_n(values, 8, 128.0);
                for (unsigned u = 0; u < 8; ++u)
                {
                    if (!temp[u][y]) continue;
                    for (unsigned x = 0; x < 8; ++x)
                        values[x] += basis[u][x] * temp[u][y];
                }
                for (unsigned x = 0; x < 8; ++x)
                    dst[y * stride + x] = static_cast<std::uint8_t>(std::clamp(std::lround(values[x]), 0L, 255L));
            }
        }

#if defined(PLAMATCH_X86_SIMD)
        PLAMATCH_AVX512 void inverse512(const Block& block, const Quantizers& quant, std::uint8_t* dst,
                                        std::size_t stride)
        {
            // Lanes are independent columns, then independent pixels. Keep the
            // reference multiply/add order: dequantizing first changes some ties.
            const auto& basis = cosineBasis();
            __m512d rows[8]{};
            for (unsigned v = 0; v < 8; ++v)
            {
                const auto raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block.data() + 8 * v));
                if (_mm256_testz_si256(raw, raw)) continue;
                const auto c = _mm512_cvtepi32_pd(raw);
                const auto q = _mm512_cvtepi32_pd(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(quant.data() + 8 * v)));
                for (unsigned y = 0; y < 8; ++y)
                {
                    const auto scaled = _mm512_mul_pd(_mm512_set1_pd(basis[v][y]), c);
                    rows[y] = _mm512_add_pd(rows[y], _mm512_mul_pd(scaled, q));
                }
            }
            for (unsigned y = 0; y < 8; ++y)
            {
                alignas(64) double temp[8];
                _mm512_store_pd(temp, rows[y]);
                auto values = _mm512_set1_pd(128);
                for (unsigned u = 0; u < 8; ++u)
                {
                    const auto product = _mm512_mul_pd(_mm512_load_pd(basis[u].data()), _mm512_set1_pd(temp[u]));
                    values = _mm512_add_pd(values, product);
                }
                // Out-of-range lround results are implementation-defined. Some
                // wide progressive quantizers can exceed a 32-bit long.
                if constexpr (sizeof(long) == 4)
                {
                    if (_mm512_cmp_pd_mask(values, _mm512_set1_pd(std::numeric_limits<long>::max()), _CMP_GT_OQ) ||
                        _mm512_cmp_pd_mask(values, _mm512_set1_pd(std::numeric_limits<long>::min()), _CMP_LT_OQ))
                        return inverse(block, quant, dst, stride);
                }
                const auto pixels = roundedSamples(values);
                const auto words = _mm_packs_epi32(_mm256_castsi256_si128(pixels), _mm256_extractf128_si256(pixels, 1));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + y * stride), _mm_packus_epi16(words, words));
            }
        }
#endif
    } // namespace

    void Component::reconstruct(std::size_t bx, std::size_t by, const Block& block) noexcept
    {
        const auto stride = cols * 8;
        auto* dst = samples.data() + by * 8 * stride + bx * 8;
#if defined(PLAMATCH_X86_SIMD)
        if (cpuFeatures().avx512) return inverse512(block, quantValues, dst, stride);
#endif
        inverse(block, quantValues, dst, stride);
    }
} // namespace plamatch::detail::jpeg
