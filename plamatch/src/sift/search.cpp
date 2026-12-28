#include <algorithm>
#include <bit>
#include <functional>
#include <numeric>

#include "../common.h"
#include "../cpu_features.h"
#include "../parallel_rows.h"
#include "matching.h"

namespace plamatch::sift_detail
{
    namespace
    {
        using Rows = std::span<const SiftDescriptor>;

        double squaredL2(const SiftDescriptor& a, const SiftDescriptor& b)
        {
            double result = 0;
            for (std::size_t k = 0; k < a.size(); ++k)
            {
                const double delta = double(a[k]) - b[k];
                result += delta * delta;
            }
            return result;
        }

#if defined(PLAMATCH_X86_SIMD)
        constexpr std::size_t tile = 32;
        constexpr std::size_t vectors = tile / 8;

        struct VectorNearest
        {
            __m512d best[vectors], second[vectors];
            __m512i indices[vectors];
        };

        PLAMATCH_AVX512_INLINE __m512d addSquared(__m512d sum, __m512d a, __m512d b)
        {
            const auto d = _mm512_sub_pd(a, b);
            return _mm512_add_pd(sum, _mm512_mul_pd(d, d));
        }

        // The same distances update both directions. Only scatter reverse
        // candidates below the previous runner-up, in ascending query order.
        PLAMATCH_AVX512_INLINE void update(VectorNearest& rows, const __m512d (&sums)[vectors], std::size_t j,
                                           std::size_t first, std::size_t count, std::vector<Nearest>& reverse)
        {
            const auto index = _mm512_set1_epi64(static_cast<long long>(j));
            for (std::size_t v = 0; v < vectors; ++v)
            {
                const auto replace = _mm512_cmp_pd_mask(sums[v], rows.best[v], _CMP_LT_OQ);
                rows.indices[v] = _mm512_mask_mov_epi64(rows.indices[v], replace, index);
                rows.second[v] = _mm512_min_pd(rows.second[v], _mm512_max_pd(rows.best[v], sums[v]));
                rows.best[v] = _mm512_min_pd(rows.best[v], sums[v]);
            }
            if (reverse.empty()) return;
            auto& back = reverse[j];
            const auto limit = _mm512_set1_pd(back.second);
            unsigned mask = 0;
            for (std::size_t v = 0; v < vectors; ++v)
                mask |= unsigned(_mm512_cmp_pd_mask(sums[v], limit, _CMP_LT_OQ)) << (8 * v);
            mask &= 0xffffffffU >> (tile - count);
            if (!mask) return;
            alignas(64) double distances[tile];
            for (std::size_t v = 0; v < vectors; ++v) _mm512_store_pd(distances + 8 * v, sums[v]);
            for (; mask; mask &= mask - 1)
            {
                const auto lane = std::countr_zero(mask);
                back.update(first + lane, distances[lane]);
            }
        }

        // Two targets reuse each load from a transposed query tile. Each
        // lane still accumulates 128 squared differences in scalar order.
        PLAMATCH_AVX512 void exact512(Rows a, Rows b, std::size_t begin, std::size_t end,
                                      std::vector<Nearest>& forward, std::vector<Nearest>& reverse,
                                      const ExecutionOptions& execution)
        {
            alignas(64) double packed[128][tile]{};
            for (auto first = begin; first < end; first += tile)
            {
                detail::checkCancelled(execution);
                const auto n = std::min(tile, end - first);
                for (std::size_t lane = 0; lane < n; ++lane)
                    for (std::size_t k = 0; k < 128; ++k) packed[k][lane] = a[first + lane][k];
                VectorNearest rows;
                for (std::size_t v = 0; v < vectors; ++v)
                {
                    rows.best[v] = rows.second[v] = _mm512_set1_pd(std::numeric_limits<double>::infinity());
                    rows.indices[v] = _mm512_set1_epi64(-1);
                }
                for (std::size_t j = 0; j < b.size(); j += 2)
                {
                    if ((j & 1023) == 0) detail::checkCancelled(execution);
                    const auto& left = b[j];
                    const auto& right = b[std::min(j + 1, b.size() - 1)];
                    auto s0 = _mm512_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
                    auto t0 = s0, t1 = s0, t2 = s0, t3 = s0;
                    for (std::size_t k = 0; k < 128; ++k)
                    {
                        const auto q0 = _mm512_load_pd(packed[k]), q1 = _mm512_load_pd(packed[k] + 8);
                        const auto q2 = _mm512_load_pd(packed[k] + 16), q3 = _mm512_load_pd(packed[k] + 24);
                        const auto l = _mm512_set1_pd(left[k]);
                        s0 = addSquared(s0, q0, l);
                        s1 = addSquared(s1, q1, l);
                        s2 = addSquared(s2, q2, l);
                        s3 = addSquared(s3, q3, l);
                        const auto r = _mm512_set1_pd(right[k]);
                        t0 = addSquared(t0, q0, r);
                        t1 = addSquared(t1, q1, r);
                        t2 = addSquared(t2, q2, r);
                        t3 = addSquared(t3, q3, r);
                    }
                    const __m512d s[]{s0, s1, s2, s3}, t[]{t0, t1, t2, t3};
                    update(rows, s, j, first, n, reverse);
                    if (j + 1 < b.size()) update(rows, t, j + 1, first, n, reverse);
                }
                for (std::size_t v = 0; v * 8 < n; ++v)
                {
                    alignas(64) double best[8], second[8];
                    alignas(64) std::size_t indices[8];
                    _mm512_store_pd(best, rows.best[v]);
                    _mm512_store_pd(second, rows.second[v]);
                    _mm512_store_si512(indices, rows.indices[v]);
                    for (std::size_t i = 0; i < 8 && v * 8 + i < n; ++i)
                        forward[first + v * 8 + i] = {indices[i], best[i], second[i]};
                }
            }
        }
#endif

        void exact(Rows a, Rows b, std::vector<Nearest>& forward, std::vector<Nearest>& reverse,
                   const ExecutionOptions& execution)
        {
            auto count = detail::searchWorkers(a.size(), b.size());
            auto partitions = a.size();
#if defined(PLAMATCH_X86_SIMD)
            const bool use512 = a.size() >= 8 && b.size() >= 8 && detail::cpuFeatures().avx512;
            if (use512)
            {
                // Split whole tiles. Only the very last one needs a tail mask.
                partitions = (a.size() + tile - 1) / tile;
                const auto grain = std::max(tile, 65536 / b.size());
                count = std::max<std::size_t>(1, std::min<std::size_t>(
                    {32, std::thread::hardware_concurrency(), a.size() / grain}));
            }
#endif
            // Cap extra reverse buffers at 32 MiB even for very asymmetric feature sets.
            if (!reverse.empty())
                count = std::min(count, 1 + (32 * 1024 * 1024 / sizeof(Nearest)) / b.size());
            std::vector<std::vector<Nearest>> partial(count - 1);
            for (auto& buffer : partial)
                buffer.resize(reverse.size());
            detail::parallelRows(partitions, count, [&](std::size_t w, std::size_t begin, std::size_t end)
            {
                auto& back = w ? partial[w - 1] : reverse;
#if defined(PLAMATCH_X86_SIMD)
                if (use512) return exact512(a, b, begin * tile, std::min(end * tile, a.size()),
                                            forward, back, execution);
#endif
                for (auto i = begin; i < end; ++i)
                {
                    detail::checkCancelled(execution);
                    for (std::size_t j = 0; j < b.size(); ++j)
                    {
                        const double distance = squaredL2(a[i], b[j]);
                        forward[i].update(j, distance);
                        if (!back.empty())
                            back[j].update(i, distance);
                    }
                }
            });
            for (const auto& buffer : partial)
                for (std::size_t j = 0; j < reverse.size(); ++j)
                {
                    reverse[j].update(buffer[j].index, buffer[j].best);
                    reverse[j].second = std::min(reverse[j].second, buffer[j].second);
                }
        }

        constexpr std::size_t leafSize = 16;
        constexpr std::size_t maxPackedRows = 32 * 1024 * 1024 / sizeof(SiftDescriptor);

#if defined(PLAMATCH_X86_SIMD)
        // Transpose one kd-tree leaf at construction. Each distance keeps
        // the scalar dimension order, including a partially visited last leaf.
        struct alignas(64) PackedLeaf
        {
            float columns[128][leafSize];
        };

        static_assert(sizeof(PackedLeaf) == leafSize * sizeof(SiftDescriptor));

        PLAMATCH_AVX512 void leafDistances(const PackedLeaf& leaf, const SiftDescriptor& query,
                                           std::size_t count, double* distances)
        {
            const unsigned lanes = (1U << count) - 1;
            const auto low = static_cast<__mmask8>(lanes), high = static_cast<__mmask8>(lanes >> 8);
            auto s0 = _mm512_setzero_pd(), s1 = s0;
            for (std::size_t k = 0; k < 128; ++k)
            {
                const auto q = _mm512_set1_pd(query[k]);
                const auto x0 = _mm512_maskz_cvtps_pd(low, _mm256_load_ps(leaf.columns[k]));
                const auto x1 = _mm512_maskz_cvtps_pd(high, _mm256_load_ps(leaf.columns[k] + 8));
                const auto d0 = _mm512_sub_pd(q, x0);
                const auto d1 = _mm512_sub_pd(q, x1);
                s0 = _mm512_add_pd(s0, _mm512_mul_pd(d0, d0));
                s1 = _mm512_add_pd(s1, _mm512_mul_pd(d1, d1));
            }
            _mm512_storeu_pd(distances, s0);
            _mm512_storeu_pd(distances + 8, s1);
        }
#endif

        // Balanced kd-tree with a fixed candidate budget. Each descriptor occurs in one leaf.
        class KdTree
        {
            struct Node
            {
                std::size_t begin, end, left = 0, right = 0, axis = 0;
                double split = 0;
#if defined(PLAMATCH_X86_SIMD)
                std::size_t block = 0;
#endif
            };
            Rows data;
            std::vector<std::size_t> order;
            std::vector<Node> nodes;
#if defined(PLAMATCH_X86_SIMD)
            std::vector<PackedLeaf> packed;
#endif

            std::size_t build(std::size_t begin, std::size_t end, const ExecutionOptions& execution)
            {
                detail::checkCancelled(execution);
                const auto id = nodes.size();
                nodes.push_back({begin, end});
                if (end - begin <= leafSize)
                    return id;
                std::array<double, 128> sum{}, square{};
                for (auto i = begin; i < end; ++i)
                {
                    const auto& row = data[order[i]];
                    for (std::size_t d = 0; d < row.size(); ++d)
                    {
                        sum[d] += row[d];
                        square[d] += double(row[d]) * row[d];
                    }
                }
                for (std::size_t d = 0; d < square.size(); ++d)
                    square[d] -= sum[d] * sum[d] / double(end - begin);
                const auto axis = std::size_t(std::max_element(square.begin(), square.end()) - square.begin());
                const auto middle = begin + (end - begin) / 2;
                std::nth_element(order.begin() + begin, order.begin() + middle, order.begin() + end,
                                 [&](auto i, auto j)
                {
                    return std::pair{data[i][axis], i} < std::pair{data[j][axis], j};
                });
                nodes[id].axis = axis;
                nodes[id].split = data[order[middle]][axis];
                const auto left = build(begin, middle, execution);
                const auto right = build(middle, end, execution);
                nodes[id].left = left;
                nodes[id].right = right;
                return id;
            }

        public:
            KdTree(Rows rows, const ExecutionOptions& execution, bool pack) : data(rows), order(rows.size())
            {
                std::iota(order.begin(), order.end(), std::size_t{0});
                build(0, rows.size(), execution);
#if defined(PLAMATCH_X86_SIMD)
                if (pack)
                {
                    // Median splitting uses at most this many leaves, including short tails.
                    packed.reserve(std::bit_ceil((rows.size() + leafSize - 1) / leafSize));
                    for (auto& node : nodes)
                    {
                        if (node.left) continue;
                        detail::checkCancelled(execution);
                        node.block = packed.size();
                        auto& leaf = packed.emplace_back();
                        for (auto i = node.begin; i < node.end; ++i)
                            for (std::size_t k = 0; k < 128; ++k)
                                leaf.columns[k][i - node.begin] = data[order[i]][k];
                    }
                }
#else
                (void)pack;
#endif
            }

            using Pending = std::vector<std::pair<double, std::size_t>>;

            Nearest query(const SiftDescriptor& row, std::size_t checks, Pending& pending) const
            {
                pending.clear();
                pending.emplace_back(0, 0);
                Nearest result;
                while (checks && !pending.empty())
                {
                    std::pop_heap(pending.begin(), pending.end(), std::greater<>{});
                    auto [bound, id] = pending.back();
                    pending.pop_back();
                    if (bound > result.second)
                        break;
                    // Max of plane distances is a lower bound even when a split axis repeats.
                    while (nodes[id].left)
                    {
                        const auto& n = nodes[id];
                        const double delta = row[n.axis] - n.split;
                        pending.emplace_back(std::max(bound, delta * delta), delta < 0 ? n.right : n.left);
                        std::push_heap(pending.begin(), pending.end(), std::greater<>{});
                        id = delta < 0 ? n.left : n.right;
                    }
                    const auto& leaf = nodes[id];
#if defined(PLAMATCH_X86_SIMD)
                    if (!packed.empty())
                    {
                        const auto count = std::min(checks, leaf.end - leaf.begin);
                        double distances[leafSize];
                        leafDistances(packed[leaf.block], row, count, distances);
                        for (std::size_t i = 0; i < count; ++i)
                            result.update(order[leaf.begin + i], distances[i]);
                        checks -= count;
                        continue;
                    }
#endif
                    for (auto i = leaf.begin; i < leaf.end && checks; ++i, --checks)
                        result.update(order[i], squaredL2(row, data[order[i]]));
                }
                return result;
            }
        };

        struct IndexPlan
        {
            std::size_t workers;
            bool pack = false;
        };

        IndexPlan planIndex(std::size_t queries, std::size_t rows, std::size_t checks)
        {
#if defined(PLAMATCH_X86_SIMD)
            // Amortize packing over enough candidate visits. Small batches, very
            // asymmetric queries and indexes over the memory budget stay scalar.
            if (checks >= leafSize && checks < rows && rows <= maxPackedRows &&
                queries >= std::max<std::size_t>(64, 4 * rows / checks) && detail::cpuFeatures().avx512)
            {
                const auto grain = std::max<std::size_t>(96, 8192 / checks);
                const auto workers = std::min<std::size_t>({24, std::thread::hardware_concurrency(), queries / grain});
                return {std::max<std::size_t>(1, workers), true};
            }
#else
            (void)rows;
#endif
            return {detail::searchWorkers(queries, checks)};
        }

        void indexed(Rows queries, Rows data, std::vector<Nearest>& result, const MatchOptions& options, IndexPlan plan)
        {
            if (data.size() <= options.siftChecks)
            {
                std::vector<Nearest> unused;
                exact(queries, data, result, unused, options.execution);
                return;
            }
            const KdTree tree(data, options.execution, plan.pack);
            detail::parallelRows(queries.size(), plan.workers, [&](std::size_t, std::size_t begin, std::size_t end)
            {
                KdTree::Pending pending;
                for (auto i = begin; i < end; ++i)
                {
                    detail::checkCancelled(options.execution);
                    result[i] = tree.query(queries[i], options.siftChecks, pending);
                }
            });
        }
    }

    std::vector<Nearest> search(const SiftFeatures& first, const SiftFeatures& second,
                                const MatchOptions& options, std::vector<Nearest>& reverse)
    {
        const Rows a = first.descriptors, b = second.descriptors;
        std::vector<Nearest> forward(a.size());
        if (a.empty() || b.size() < 2)
            return forward;
        if (!options.siftChecks || (b.size() <= options.siftChecks && (!options.mutual || a.size() <= options.siftChecks)))
            exact(a, b, forward, reverse, options.execution);
        else
        {
            auto f = planIndex(a.size(), b.size(), options.siftChecks);
            auto r = options.mutual ? planIndex(b.size(), a.size(), options.siftChecks) : IndexPlan{0};
            // Independent trees can run together. Limit both directions to 24
            // threads and 32 MiB of transposed leaf storage in total.
            const auto threads = std::min<std::size_t>(24, std::thread::hardware_concurrency());
            if (f.pack && r.pack && threads >= 4 && std::min(a.size(), b.size()) >= 512 &&
                std::max(a.size(), b.size()) <= maxPackedRows / 2)
            {
                f.workers = std::min(f.workers, threads / 2);
                r.workers = std::min(r.workers, threads / 2);
                detail::parallelRows(2, 2, [&](std::size_t w, std::size_t, std::size_t)
                {
                    if (w) indexed(b, a, reverse, options, r);
                    else indexed(a, b, forward, options, f);
                });
            }
            else
            {
                indexed(a, b, forward, options, f);
                if (options.mutual) indexed(b, a, reverse, options, r);
            }
        }
        return forward;
    }
} // namespace plamatch::sift_detail
