#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <numeric>

#include "tiles.h"
#include "../cpu_features.h"
#include "../parallel_rows.h"

namespace plamatch::sift_detail
{
    namespace
    {
        bool solve(double matrix[3][3], const double gradient[3], std::array<double, 3>& offset)
        {
            double augmented[3][4]{};
            for (int row = 0; row < 3; ++row)
            {
                for (int col = 0; col < 3; ++col)
                {
                    augmented[row][col] = matrix[row][col];
                }
                augmented[row][3] = -gradient[row];
            }
            for (int col = 0; col < 3; ++col)
            {
                int pivot = col;
                for (int row = col + 1; row < 3; ++row)
                {
                    if (std::abs(augmented[row][col]) > std::abs(augmented[pivot][col]))
                    {
                        pivot = row;
                    }
                }
                if (std::abs(augmented[pivot][col]) < 1e-12)
                {
                    return false;
                }
                for (int k = col; k < 4; ++k)
                {
                    std::swap(augmented[pivot][k], augmented[col][k]);
                }
                const double diagonal = augmented[col][col];
                for (int k = col; k < 4; ++k)
                {
                    augmented[col][k] /= diagonal;
                }
                for (int row = 0; row < 3; ++row)
                {
                    if (row == col)
                    {
                        continue;
                    }
                    const double factor = augmented[row][col];
                    for (int k = col; k < 4; ++k)
                    {
                        augmented[row][k] -= factor * augmented[col][k];
                    }
                }
            }
            for (int i = 0; i < 3; ++i)
            {
                offset[i] = augmented[i][3];
            }
            return true;
        }

        // Keep the original float subtraction before promoting samples for refinement.
        // Only a few extrema ever need random access to the difference images.
        float difference(const auto& g, int level, int x, int y)
        {
            return g.row(level + 1, y)[x] - g.row(level, y)[x];
        }

        bool refine(const auto& g, int x, int y, int level, const SiftOptions& options, Candidate& output)
        {
            std::array<double, 3> offset{};
            double gradient[3]{}, hessian[3][3]{};
            bool converged = false;
            const int width = static_cast<int>(g.width()), height = static_cast<int>(g.height());
            const int seedY = y;
            for (int iteration = 0; iteration < refineIterations; ++iteration)
            {
                if (y < border || y >= height - border || level < 1 || level > options.intervals) return false;
                // A short tile can have an artificial edge inside the full
                // refinement range. Request a retry before rejecting or reading it.
                if constexpr (requires { g.covers(x, y, seedY); })
                    if (!g.covers(x, y, seedY)) return false;
                if (x < border || x >= width - border) return false;
                const auto value = [&](int dx, int dy, int dl)
                {
                    return double(difference(g, level + dl, x + dx, y + dy));
                };
                const auto center = value(0, 0, 0);
                gradient[0] = (value(1, 0, 0) - value(-1, 0, 0)) * 0.5;
                gradient[1] = (value(0, 1, 0) - value(0, -1, 0)) * 0.5;
                gradient[2] = (value(0, 0, 1) - value(0, 0, -1)) * 0.5;
                hessian[0][0] = value(1, 0, 0) + value(-1, 0, 0) - 2 * center;
                hessian[1][1] = value(0, 1, 0) + value(0, -1, 0) - 2 * center;
                hessian[2][2] = value(0, 0, 1) + value(0, 0, -1) - 2 * center;
                hessian[0][1] = hessian[1][0] =
                    (value(1, 1, 0) - value(-1, 1, 0) - value(1, -1, 0) + value(-1, -1, 0)) * 0.25;
                hessian[0][2] = hessian[2][0] =
                    (value(1, 0, 1) - value(-1, 0, 1) - value(1, 0, -1) + value(-1, 0, -1)) * 0.25;
                hessian[1][2] = hessian[2][1] =
                    (value(0, 1, 1) - value(0, -1, 1) - value(0, 1, -1) + value(0, -1, -1)) * 0.25;
                if (!solve(hessian, gradient, offset))
                {
                    return false;
                }
                if (std::all_of(offset.begin(), offset.end(), [](double v) { return std::abs(v) < 0.5; }))
                {
                    converged = true;
                    break;
                }
                if (std::any_of(
                        offset.begin(), offset.end(), [](double v) { return !std::isfinite(v) || std::abs(v) > maxStep; }))
                {
                    return false;
                }
                x += static_cast<int>(std::round(offset[0]));
                y += static_cast<int>(std::round(offset[1]));
                level += static_cast<int>(std::round(offset[2]));
            }
            if (!converged)
            {
                return false;
            }
            const double contrast = difference(g, level, x, y) +
                                    0.5 * (gradient[0] * offset[0] + gradient[1] * offset[1] + gradient[2] * offset[2]);
            const auto det = hessian[0][0] * hessian[1][1] - hessian[0][1] * hessian[0][1];
            const auto trace = hessian[0][0] + hessian[1][1];
            if (std::abs(contrast) * options.intervals < options.contrastThreshold || det <= 0 ||
                trace * trace * options.edgeThreshold >= det * std::pow(options.edgeThreshold + 1, 2))
            {
                return false;
            }
            output = {x + g.left + offset[0],
                      y + g.origin + offset[1],
                      options.sigma * std::exp2((level + offset[2]) / options.intervals),
                      std::abs(contrast),
                      level};
            return true;
        }

        void checkExtremum(const auto& g, int x, int y, int level, double threshold, const SiftOptions& options,
                           std::vector<Candidate>& out)
        {
            const float value = difference(g, level, x, y);
            if (std::abs(value) < threshold) return;
            const auto rejects = [&](float v) { return value > 0 ? value <= v : value >= v; };
            if (rejects(difference(g, level, x - 1, y)) || rejects(difference(g, level, x + 1, y))) return;
            for (const int dl : {0, -1, 1})
            {
                for (int dy = -1; dy <= 1; ++dy)
                {
                    if (!dl && !dy) continue; // Already checked this row.
                    for (int dx = -1; dx <= 1; ++dx)
                        if (rejects(difference(g, level + dl, x + dx, y + dy))) return;
                }
            }
            Candidate c;
            if (refine(g, x, y, level, options, c)) out.push_back(c);
        }

#if defined(PLAMATCH_X86_SIMD)
        // Each mask is a conservative subset of the checks in checkExtremum.
        // Repeat the double threshold there, even if its float conversion rounded down.
        PLAMATCH_AVX512_INLINE unsigned peaks(__m512 v, __m512 a, __m512 b, __m512 c, __m512 d, __m512 high, __m512 low)
        {
            const auto largest = _mm512_max_ps(_mm512_max_ps(a, b), _mm512_max_ps(c, d));
            const auto smallest = _mm512_min_ps(_mm512_min_ps(a, b), _mm512_min_ps(c, d));
            return _mm512_mask_cmp_ps_mask(_mm512_cmp_ps_mask(v, high, _CMP_GE_OQ), v, largest, _CMP_GT_OQ) |
                   _mm512_mask_cmp_ps_mask(_mm512_cmp_ps_mask(v, low, _CMP_LE_OQ), v, smallest, _CMP_LT_OQ);
        }

        // Reject non-extrema in groups of 16. The scalar check repeats the
        // double threshold test, including values rounded down to a float here.
        PLAMATCH_AVX512 int screenRow(const Band& g, int y, int level, double threshold, const SiftOptions& options,
                                      std::vector<Candidate>& out)
        {
            const auto w = g[0].width;
            const auto* a = g[level].gray.data() + y * w;
            const auto* b = g[level + 1].gray.data() + y * w;
            const auto high = _mm512_set1_ps(static_cast<float>(threshold));
            const auto low = _mm512_set1_ps(static_cast<float>(-threshold));
            int x = border;
            for (; x + 16 <= static_cast<int>(w) - border; x += 16)
            {
                const auto v = _mm512_sub_ps(_mm512_loadu_ps(b + x), _mm512_loadu_ps(a + x));
                const auto left = _mm512_sub_ps(_mm512_loadu_ps(b + x - 1), _mm512_loadu_ps(a + x - 1));
                const auto right = _mm512_sub_ps(_mm512_loadu_ps(b + x + 1), _mm512_loadu_ps(a + x + 1));
                const auto above = _mm512_sub_ps(_mm512_loadu_ps(b + x - w), _mm512_loadu_ps(a + x - w));
                const auto below = _mm512_sub_ps(_mm512_loadu_ps(b + x + w), _mm512_loadu_ps(a + x + w));
                unsigned mask = peaks(v, left, right, above, below, high, low);
                for (; mask; mask &= mask - 1)
                    checkExtremum(g, x + std::countr_zero(mask), y, level, threshold, options, out);
            }
            return x;
        }
#endif
    } // namespace

#if defined(PLAMATCH_X86_SIMD)
    // Share the six Gaussian loads across the three interior DoG scales.
    // At every center test its two scale neighbours and the adjacent columns.
    template<std::size_t Depth>
    PLAMATCH_AVX512 void RollingTile<Depth>::detectRow(int y, int begin, int end, const SiftOptions& options,
                                                       std::span<std::vector<Candidate>, 3> found) const
    {
        const auto threshold = 0.5 * options.contrastThreshold / options.intervals;
        const auto high = _mm512_set1_ps(static_cast<float>(threshold));
        const auto low = _mm512_set1_ps(static_cast<float>(-threshold));
        const float* lines[Tile::levels];
        for (int l = 0; l < Tile::levels; ++l) lines[l] = this->row(l, y);
        int x = begin;
        for (; x + 16 <= end; x += 16)
        {
            const auto g0 = _mm512_loadu_ps(lines[0] + x), g1 = _mm512_loadu_ps(lines[1] + x);
            const auto g2 = _mm512_loadu_ps(lines[2] + x), g3 = _mm512_loadu_ps(lines[3] + x);
            const auto g4 = _mm512_loadu_ps(lines[4] + x), g5 = _mm512_loadu_ps(lines[5] + x);
            const auto d0 = _mm512_sub_ps(g1, g0), d1 = _mm512_sub_ps(g2, g1), d2 = _mm512_sub_ps(g3, g2);
            const auto d3 = _mm512_sub_ps(g4, g3), d4 = _mm512_sub_ps(g5, g4);
            const auto l1 = _mm512_loadu_ps(lines[1] + x - 1), r1 = _mm512_loadu_ps(lines[1] + x + 1);
            const auto l2 = _mm512_loadu_ps(lines[2] + x - 1), r2 = _mm512_loadu_ps(lines[2] + x + 1);
            const auto l3 = _mm512_loadu_ps(lines[3] + x - 1), r3 = _mm512_loadu_ps(lines[3] + x + 1);
            const auto l4 = _mm512_loadu_ps(lines[4] + x - 1), r4 = _mm512_loadu_ps(lines[4] + x + 1);
            const auto m1 = peaks(d1, d0, d2, _mm512_sub_ps(l2, l1), _mm512_sub_ps(r2, r1), high, low);
            const auto m2 = peaks(d2, d1, d3, _mm512_sub_ps(l3, l2), _mm512_sub_ps(r3, r2), high, low);
            const auto m3 = peaks(d3, d2, d4, _mm512_sub_ps(l4, l3), _mm512_sub_ps(r4, r3), high, low);
            std::uint64_t mask = m1 | (std::uint64_t(m2) << 16) | (std::uint64_t(m3) << 32);
            for (; mask; mask &= mask - 1)
            {
                const int bit = std::countr_zero(mask);
                checkExtremum(*this, x + bit % 16, y, 1 + bit / 16, threshold, options, found[bit / 16]);
            }
        }
        for (; x < end; ++x)
            for (int l = 1; l <= 3; ++l) checkExtremum(*this, x, y, l, threshold, options, found[l - 1]);
    }

    template struct RollingTile<Tile::shortRows>;
    template struct RollingTile<Tile::compactRows>;
    template struct RollingTile<Tile::maxRows>;
#endif

    void detectBand(Band g, std::size_t first, std::size_t end, const SiftOptions& options,
                    detail::CpuTeam team, Detections& detections)
    {
        const auto w = g[0].width, rows = end - first;
        const auto threshold = 0.5 * options.contrastThreshold / options.intervals;
        const auto workers = std::max<std::size_t>(1, std::min<std::size_t>(
            {team.limit, std::thread::hardware_concurrency(), w * rows / detail::scaleSpaceGrain, rows}));
        Detections stripes(workers * options.intervals);
        detail::parallelCpuRows(team, rows * options.intervals, workers,
            [&](std::size_t worker, std::size_t begin, std::size_t finish)
        {
            for (auto i = begin; i < finish; ++i)
            {
                detail::checkCancelled(options.execution);
                const int level = 1 + static_cast<int>(i / rows), y = static_cast<int>(first + i % rows);
                auto& out = stripes[(level - 1) * workers + worker];
                int x = border;
#if defined(PLAMATCH_X86_SIMD)
                if (detail::cpuFeatures().avx512) x = screenRow(g, y, level, threshold, options, out);
#endif
                for (; x < static_cast<int>(w) - border; ++x)
                    checkExtremum(g, x, y, level, threshold, options, out);
            }
        });
        for (std::size_t i = 0; i < stripes.size(); ++i)
        {
            auto& level = detections[i / workers];
            level.insert(level.end(), stripes[i].begin(), stripes[i].end());
        }
    }

    std::vector<Candidate> mergeDetections(const Detections& detections, std::size_t height, std::size_t levels)
    {
        const auto less = [](const Candidate& a, const Candidate& b)
        {
            if (a.level != b.level) return a.level < b.level;
            return a.y == b.y ? a.x < b.x : a.y < b.y;
        };
        std::vector<Candidate> result;
        std::size_t count = 0;
        for (const auto& block : detections) count += block.size();
        const auto bins = height * levels;
        if (bins && count >= std::max<std::size_t>(2048, bins))
        {
            // Workers can finish out of order and refinement can change the
            // level. Partition by the final level and integer row, then sort
            // the fractional coordinates within each row.
            const auto bin = [height](const Candidate& c)
            {
                return (c.level - 1) * height + static_cast<std::size_t>(c.y);
            };
            std::vector<std::size_t> ends(bins + 1);
            for (const auto& block : detections)
                for (const auto& c : block) ++ends[bin(c) + 1];
            std::partial_sum(ends.begin(), ends.end(), ends.begin());
            result.resize(count);
            for (const auto& block : detections)
                for (const auto& c : block) result[ends[bin(c)]++] = c;
            auto begin = result.begin();
            for (auto offset : ends)
            {
                auto end = result.begin() + offset;
                if (end - begin > 1) std::sort(begin, end, less);
                begin = end;
            }
        }
        else
        {
            result.reserve(count);
            for (const auto& block : detections) result.insert(result.end(), block.begin(), block.end());
            std::sort(result.begin(), result.end(), less);
        }
        // Near-duplicates can straddle integer rows.
        result.erase(
            std::unique(result.begin(),
                        result.end(),
                        [](const Candidate& a, const Candidate& b)
                        { return a.level == b.level && std::abs(a.x - b.x) < 1e-4 && std::abs(a.y - b.y) < 1e-4; }),
            result.end());
        return result;
    }
} // namespace plamatch::sift_detail
