// Adapted from PlaScan PlaMatch-HCT CPU source; see docs/ALGORITHM_REVIEW.md.
#include <algorithm>
#include <bit>
#include <cmath>

#include "internal.h"
#include "../cpu_features.h"
#include "../parallel_rows.h"

namespace plamatch::hct_detail
{
    namespace
    {
        // A 2x2 winner and its derivative stencil need four adjacent response rows.
        // Keep global image coordinates for subpixel refinement and border checks.
        struct ResponseRows
        {
            const float* rows[kGaussianLevels][4];
            int first;

            float at(int level, int x, int y) const { return rows[level][y - first][x]; }
        };

#if defined(PLAMATCH_X86_SIMD)
        PLAMATCH_AVX512 std::size_t laplacianInterior(const float* row, std::size_t w, float gain, float* dst)
        {
            const auto* above = row - w;
            const auto* below = row + w;
            const auto mult = _mm512_set1_ps(gain);
            const auto four = _mm512_set1_ps(4.f);
            std::size_t x = 1;
            for (; x + 16 < w; x += 16)
            {
                auto value = _mm512_mul_ps(_mm512_loadu_ps(row + x), four);
                value = _mm512_sub_ps(value, _mm512_loadu_ps(row + x - 1));
                value = _mm512_sub_ps(value, _mm512_loadu_ps(row + x + 1));
                value = _mm512_sub_ps(value, _mm512_loadu_ps(above + x));
                value = _mm512_sub_ps(value, _mm512_loadu_ps(below + x));
                _mm512_storeu_ps(dst + x, _mm512_mul_ps(value, mult));
            }
            return x;
        }
#endif

        void laplacianRow(const Image& image, std::size_t y, float sigma, float* dst, bool vectorized)
        {
            const auto w = image.width;
            if (y + 1 == image.height)
            {
                std::fill_n(dst, w, 0.f);
                return;
            }
            dst[0] = dst[w - 1] = 0.f;
            const auto* row = image.gray.data() + y * w;
            const auto* above = row - w;
            const auto* below = row + w;
            const float gain = sigma * sigma;
            std::size_t x = 1;
#if defined(PLAMATCH_X86_SIMD)
            if (vectorized) x = laplacianInterior(row, w, gain, dst);
#else
            (void)vectorized;
#endif
            for (; x + 1 < w; ++x)
                dst[x] = (4.0F * row[x] - row[x - 1] - row[x + 1] - above[x] - below[x]) * gain;
        }
    }

    bool solve3x3(const float h[3][3], const float gradient[3], float offset[3])
    {
        // Exact scalar cofactor expansion and grouping used by 0x26E5003--
        // 0x26E518B.  A generic inverse is algebraically equivalent, but its
        // rounding changes a small number of refined extrema and descriptor bits.
        const float cofactor_xz = h[0][1] * h[1][2] - h[1][1] * h[0][2];
        const float cofactor_xx = h[1][1] * h[2][2] - h[1][2] * h[1][2];
        const float cofactor_xy = h[0][2] * h[1][2] - h[2][2] * h[0][1];
        const float determinant =
            h[0][0] * cofactor_xx - (h[2][2] * h[0][1] - h[0][2] * h[1][2]) * h[0][1] + cofactor_xz * h[0][2];
        if (determinant == 0.0F)
            return false;
        const float inverse_determinant = 1.0F / determinant;
        offset[0] = -(cofactor_xz * gradient[2] + (cofactor_xy * gradient[1] + cofactor_xx * gradient[0])) *
                    inverse_determinant;
        const float cofactor_yz = h[0][1] * h[0][2] - h[1][2] * h[0][0];
        offset[1] = -((cofactor_xy * gradient[0] + (h[2][2] * h[0][0] - h[0][2] * h[0][2]) * gradient[1]) +
                      cofactor_yz * gradient[2]) *
                    inverse_determinant;
        const float cofactor_zz = h[0][0] * h[1][1] - h[0][1] * h[0][1];
        offset[2] =
            -(cofactor_yz * gradient[1] + cofactor_xz * gradient[0] + cofactor_zz * gradient[2]) * inverse_determinant;
        return true;
    }

    static bool refine_extremum(const GaussianBand& band, const ResponseRows& responses,
                                int level, int x, int y, Candidate& candidate)
    {
        const auto value = [&](int dl, int dx, int dy)
        {
            return responses.at(level + dl, x + dx, y + dy);
        };
        const float center = value(0, 0, 0);
        const float gradient[3] = {0.5F * (value(0, 1, 0) - value(0, -1, 0)),
                                   0.5F * (value(0, 0, 1) - value(0, 0, -1)),
                                   0.5F * (value(1, 0, 0) - value(-1, 0, 0))};
        float hessian[3][3]{};
        hessian[0][0] = value(0, 1, 0) + value(0, -1, 0) - 2.0F * center;
        hessian[1][1] = value(0, 0, 1) + value(0, 0, -1) - 2.0F * center;
        hessian[2][2] = value(1, 0, 0) + value(-1, 0, 0) - 2.0F * center;
        // 0x26E4E16--0x26E4F2D does not evaluate the algebraically equivalent
        // left-associated `a-b-c+d`.  Its scalar SSE order is
        // up_left + ((down_right - down_left) - up_right), followed by *0.25.
        // South Building has real cases where those associations differ by one
        // ULP and move the refined response/selector rank.
        const float hxy_difference = value(0, -1, -1) + ((value(0, 1, 1) - value(0, -1, 1)) - value(0, 1, -1));
        hessian[0][1] = hessian[1][0] = hxy_difference * 0.25F;
        hessian[0][2] = hessian[2][0] = 0.25F * (value(1, 1, 0) - value(1, -1, 0) - value(-1, 1, 0) + value(-1, -1, 0));
        hessian[1][2] = hessian[2][1] = 0.25F * (value(1, 0, 1) - value(1, 0, -1) - value(-1, 0, 1) + value(-1, 0, -1));
        float offset[3]{};
        if (!solve3x3(hessian, gradient, offset))
            return false;
        if (std::abs(offset[0]) > 1.0F || std::abs(offset[1]) > 1.0F || std::abs(offset[2]) > 1.0F)
            return false;

        const float det = hessian[0][0] * hessian[1][1] - hessian[0][1] * hessian[0][1];
        if (det <= 0.0F)
            return false;
        const float trace = hessian[0][0] + hessian[1][1];
        if (trace * trace / det >= 12.1F)
            return false;

        // 0x26E52C2/0x26E52D9 first adds the sub-pixel offset to the integer
        // coordinate and only then adds the 0.5 pixel-centre shift.  Reassociating
        // these additions is not bit-equivalent for coordinates around 2^11.
        candidate.x = (offset[0] + static_cast<float>(x)) + 0.5F;
        candidate.y = (offset[1] + static_cast<float>(y)) + 0.5F;
        const float scale_exponent = (static_cast<float>(level) + offset[2]) / static_cast<float>(kIntervals);
        candidate.scale =
            static_cast<float>(std::pow(2.0, static_cast<double>(scale_exponent)) * static_cast<double>(kSigma0));
        const float refined_response =
            center + (gradient[2] * offset[2] + (gradient[1] * offset[1] + gradient[0] * offset[0])) * 0.5F;
        candidate.response = std::abs(refined_response) * static_cast<float>(kIntervals);
        candidate.laplacian_sign = refined_response < 0.0F ? -1 : 1;
        candidate.level = level;
        // The recovered refiner performs this check after sub-pixel/scale
        // interpolation.  It is not a scan-loop border based on the discrete
        // level sigma: border = refined_scale * 7 (0x26E4AA0).
        const float border = candidate.scale * 7.0F;
        if (border > candidate.x || border > candidate.y ||
            candidate.x > static_cast<float>(band.gaussian[0].width) - border ||
            candidate.y > static_cast<float>(band.fullHeight) - border)
            return false;
        return true;
    }

    namespace
    {
        // Seven neighbours belong to the same 2x2x2 block. A tie there is
        // resolved by scan order. The other 19 neighbours must be strictly worse.
        template<bool maximum>
        bool outsideExtremum(const ResponseRows& responses, int blockLevel, int x, int index, float value)
        {
            const auto worse = [=](float sample) { return maximum ? sample < value : sample > value; };
            const auto rowWorse = [=](const float* row)
            {
                return worse(row[x]) && worse(row[x - 1]) && worse(row[x + 1]);
            };
            const int otherLevel = index & 4 ? blockLevel + 2 : blockLevel - 1;
            const int y = 1 + ((index >> 1) & 1);
            const auto* outside = responses.rows[otherLevel];
            if (!rowWorse(outside[y])) return false;
            const int column = index & 1 ? x + 1 : x - 1;
            const int edge = index & 2 ? 3 : 0;
            for (int l = blockLevel; l < blockLevel + 2; ++l)
            {
                const auto* rows = responses.rows[l];
                if (!worse(rows[1][column]) || !worse(rows[2][column]) || !rowWorse(rows[edge]))
                    return false;
            }
            return rowWorse(outside[y - 1]) && rowWorse(outside[y + 1]);
        }

        struct BlockRow
        {
            const GaussianBand& band;
            const ResponseRows& responses;
            int blockLevel;
            int blockY;
            int octaveIndex;
            float threshold;
            std::vector<Candidate>& output;

            template<bool maximum>
            void emit(int blockX, int index, float value) const
            {
                const int l = blockLevel + (index >> 2);
                const int x = blockX + (index & 1);
                const int y = blockY + ((index >> 1) & 1);
                if (l > kIntervals || x + 2 >= int(band.gaussian[0].width) ||
                    y + 2 >= band.fullHeight ||
                    !outsideExtremum<maximum>(responses, blockLevel, x, index, value))
                    return;
                Candidate candidate;
                if (!refine_extremum(band, responses, l, x, y, candidate) || candidate.response < threshold)
                    return;
                candidate.octave = octaveIndex;
                output.push_back(candidate);
            }

            void scanBlock(int x) const
            {
                const auto* low = responses.rows[blockLevel];
                const auto* high = responses.rows[blockLevel + 1];
                const float values[8] = {low[1][x], low[1][x + 1], low[2][x], low[2][x + 1],
                                         high[1][x], high[1][x + 1], high[2][x], high[2][x + 1]};
                float peak = values[0], trough = values[0];
                for (int i = 1; i < 8; ++i)
                {
                    peak = std::max(peak, values[i]);
                    trough = std::min(trough, values[i]);
                }
                // Preserve level, row and column order on ties, maximum first.
                const auto first = [&](float value)
                {
                    for (int i = 0; i < 7; ++i)
                        if (values[i] == value) return i;
                    return 7;
                };
                if (peak >= 0.f) emit<true>(x, first(peak), peak);
                if (trough <= 0.f && trough != peak) emit<false>(x, first(trough), trough);
            }

#if defined(PLAMATCH_X86_SIMD)
            // Each lane is a column in the 2x2x2 block. A winning column
            // must beat its outside neighbour and may tie its partner. Test
            // the two common neighbours on the exterior scale as well.
            PLAMATCH_AVX512 void scan512() const
            {
                const int width = int(band.gaussian[0].width);
                const auto* l = responses.rows[blockLevel];
                const auto* h = responses.rows[blockLevel + 1];
                const auto* lower = responses.rows[blockLevel - 1];
                const auto zero = _mm512_setzero_ps();
                int x = 1;
                for (; x + 15 < width; x += 14)
                {
                    const auto a = _mm512_loadu_ps(l[1] + x);
                    const auto b = _mm512_loadu_ps(l[2] + x);
                    const auto c = _mm512_loadu_ps(h[1] + x);
                    const auto d = _mm512_loadu_ps(h[2] + x);
                    const auto lowMax = _mm512_max_ps(a, b);
                    const auto lowMin = _mm512_min_ps(a, b);
                    const auto peak = _mm512_max_ps(lowMax, _mm512_max_ps(c, d));
                    const auto trough = _mm512_min_ps(lowMin, _mm512_min_ps(c, d));
                    const auto below1 = _mm512_loadu_ps(lower[1] + x);
                    const auto below2 = _mm512_loadu_ps(lower[2] + x);
                    const auto lowPeak = _mm512_cmp_ps_mask(peak, lowMax, _CMP_EQ_OQ);
                    const auto lowTrough = _mm512_cmp_ps_mask(trough, lowMin, _CMP_EQ_OQ);
                    unsigned maxima = lowPeak & _mm512_cmp_ps_mask(peak, _mm512_max_ps(below1, below2), _CMP_GT_OQ);
                    unsigned minima = lowTrough & _mm512_cmp_ps_mask(trough, _mm512_min_ps(below1, below2), _CMP_LT_OQ);
                    if (blockLevel + 1 <= kIntervals)
                    {
                        const auto* upper = responses.rows[blockLevel + 2];
                        const auto above1 = _mm512_loadu_ps(upper[1] + x);
                        const auto above2 = _mm512_loadu_ps(upper[2] + x);
                        maxima |= ~lowPeak & _mm512_cmp_ps_mask(peak, _mm512_max_ps(above1, above2), _CMP_GT_OQ);
                        minima |= ~lowTrough & _mm512_cmp_ps_mask(trough, _mm512_min_ps(above1, above2), _CMP_LT_OQ);
                    }
                    maxima &= _mm512_cmp_ps_mask(peak, zero, _CMP_GE_OQ);
                    minima &= _mm512_cmp_ps_mask(trough, zero, _CMP_LE_OQ);
                    // Seven pairs occupy lanes 1..14. Lanes 0 and 15 are
                    // the two outside neighbours, also used by adjacent vectors.
                    const auto partner = _mm512_setr_epi32(0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 15);
                    maxima &= _mm512_cmp_ps_mask(peak, _mm512_permutexvar_ps(partner, peak), _CMP_GE_OQ);
                    minima &= _mm512_cmp_ps_mask(trough, _mm512_permutexvar_ps(partner, trough), _CMP_LE_OQ);
                    maxima &= _mm512_cmp_ps_mask(peak, _mm512_permute_ps(peak, 0xb1), _CMP_GT_OQ);
                    minima &= _mm512_cmp_ps_mask(trough, _mm512_permute_ps(trough, 0xb1), _CMP_LT_OQ);
                    const auto cols = maxima | minima;
                    for (unsigned blocks = (cols | (cols >> 1)) & 0x2aaa; blocks; blocks &= blocks - 1)
                        scanBlock(x + std::countr_zero(blocks));
                }
                for (++x; x + 2 < width; x += 2) scanBlock(x);
            }
#endif

            void scan() const
            {
                const auto width = int(band.gaussian.front().width);
                for (int x = 2; x + 2 < width; x += 2) scanBlock(x);
            }
        };
    }

    void detect_candidates(const Octave& octave, const std::array<float, kGaussianLevels>& sigmas,
                           int octave_index, const HctOptions& options, std::vector<Candidate>& result)
    {
        const auto& g = octave.gaussian;
        const GaussianBand band{{g[0], g[1], g[2], g[3], g[4]}, 0, int(g[0].height)};
        std::vector<float> scratch;
        detectBand(band, sigmas, octave_index, options, result, result, scratch);
    }

    void detectBand(const GaussianBand& band, const std::array<float, kGaussianLevels>& sigmas,
                    int octave_index, const HctOptions& options, std::vector<Candidate>& lower, std::vector<Candidate>& upper,
                    std::vector<float>& scratch, detail::CpuTeam team)
    {
        const auto& execution = options.execution;
        const int width = static_cast<int>(band.gaussian[0].width);
        const int height = static_cast<int>(band.gaussian[0].height);
        detail::checkCancelled(execution);
        if (width < 5 || height < 5) return;
#if defined(PLAMATCH_X86_SIMD)
        const bool vectorized = detail::cpuFeatures().avx512 && width >= 32;
#else
        constexpr bool vectorized = false;
#endif
        const auto block_rows = std::size_t((height - 3) / 2);
        const auto pixels = std::size_t(width) * height;
        const std::size_t cap = pixels >= 4 * 1024 * 1024 ? 24 : 16;
        // Scalar detection scans every block, so smaller stripes pay off even with std::async.
        const auto grain = vectorized ? detail::scaleSpaceGrain : std::size_t{64 * 1024};
        const auto workers = std::max<std::size_t>(1, std::min<std::size_t>(
            {cap, team.limit, std::thread::hardware_concurrency(), block_rows / 16, pixels / grain}));
        // Convolution has finished with its row rings. Each stripe overwrites
        // all four rows per level before reading a response from this storage.
        const auto stride = 4 * kGaussianLevels * std::size_t(width);
        if (scratch.size() < workers * stride)
        {
            if (scratch.capacity() < workers * stride) scratch.clear();
            scratch.resize(workers * stride);
        }
        std::vector<std::array<std::vector<Candidate>, 2>> stripes(workers);
        detail::parallelCpuRows(team, block_rows, workers, [&](std::size_t worker, std::size_t begin, std::size_t end)
        {
            auto* ring = scratch.data() + worker * stride;
            ResponseRows responses{};
            for (auto i = begin; i < end; ++i)
            {
                detail::checkCancelled(execution);
                const int block_y = 2 + 2 * int(i);
                responses.first = band.firstRow + block_y - 1;
                for (int level = 0; level < kGaussianLevels; ++level)
                {
                    for (int j = 0; j < 4; ++j)
                    {
                        const int y = block_y - 1 + j;
                        auto* row = ring + (4 * level + (y & 3)) * std::size_t(width);
                        responses.rows[level][j] = row;
                        if (i == begin || j >= 2)
                            laplacianRow(band.gaussian[level], y, sigmas[level], row, vectorized);
                    }
                }
                for (int depth = 0; depth < 2; ++depth)
                {
                    const BlockRow row{band, responses, 1 + 2 * depth, band.firstRow + block_y, octave_index,
                                       options.contrastThreshold, stripes[worker][depth]};
#if defined(PLAMATCH_X86_SIMD)
                    if (vectorized) row.scan512();
                    else
#endif
                        row.scan();
                }
            }
        });
        // Preserve scale-major order and the original tie order across stripe boundaries.
        for (int depth = 0; depth < 2; ++depth)
        {
            auto& output = depth ? upper : lower;
            for (auto& stripe : stripes)
                output.insert(output.end(), stripe[depth].begin(), stripe[depth].end());
        }
    }
} // namespace plamatch::hct_detail
