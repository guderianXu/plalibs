#include <algorithm>
#include <array>
#include <functional>
#include <numeric>
#include <random>
#include <utility>

#include "../common.h"
#include "../cpu_features.h"
#include "../parallel_rows.h"
#include "index.h"
#include "guided_internal.h"

namespace plamatch::hct_detail
{
    namespace
    {
        constexpr std::uint32_t treeCount = 8;
        constexpr std::uint32_t leafLimit = 200;
        constexpr std::size_t checkBudget = 1000;

        void consider(NearestTwo& best, std::uint32_t row, std::uint32_t distance)
        {
            if (distance >= best.secondDistance) return;
            best.second = row;
            best.secondDistance = distance;
            if (distance < best.firstDistance)
            {
                std::swap(best.first, best.second);
                std::swap(best.firstDistance, best.secondDistance);
            }
        }

#if defined(PLAMATCH_X86_SIMD)
        PLAMATCH_VPOPCNT std::uint32_t vectorDistance(const BinaryDescriptor& a, const BinaryDescriptor& b)
        {
            static_assert(sizeof(BinaryDescriptor) == 64);
            const auto diff = _mm512_xor_si512(_mm512_loadu_si512(a.data()), _mm512_loadu_si512(b.data()));
            return static_cast<std::uint32_t>(_mm512_reduce_add_epi64(_mm512_popcnt_epi64(diff)));
        }

        // Rank by (distance, centre) so a tie still picks the first centre.
        PLAMATCH_VPOPCNT void labelRows(const auto& descriptors, const std::uint32_t* indices,
                                         const std::array<std::uint32_t, 4>& centers, std::uint8_t* labels,
                                         std::size_t count)
        {
            const auto a = _mm512_load_si512(descriptors[centers[0]].bytes.data());
            const auto b = _mm512_load_si512(descriptors[centers[1]].bytes.data());
            const auto c = _mm512_load_si512(descriptors[centers[2]].bytes.data());
            const auto d = _mm512_load_si512(descriptors[centers[3]].bytes.data());
            for (std::size_t i = 0; i < count; ++i)
            {
                const auto q = _mm512_load_si512(descriptors[indices[i]].bytes.data());
                const auto d0 = _mm512_reduce_add_epi64(_mm512_popcnt_epi64(_mm512_xor_si512(q, a)));
                const auto d1 = _mm512_reduce_add_epi64(_mm512_popcnt_epi64(_mm512_xor_si512(q, b)));
                const auto d2 = _mm512_reduce_add_epi64(_mm512_popcnt_epi64(_mm512_xor_si512(q, c)));
                const auto d3 = _mm512_reduce_add_epi64(_mm512_popcnt_epi64(_mm512_xor_si512(q, d)));
                const auto best = std::min(std::min(d0 * 4, d1 * 4 + 1), std::min(d2 * 4 + 2, d3 * 4 + 3));
                labels[i] = static_cast<std::uint8_t>(best & 3);
            }
        }

        PLAMATCH_VPOPCNT NearestTwo scanAll(const BinaryDescriptor& descriptor, const auto& descriptors,
                                              bool& tied)
        {
            const auto query = _mm512_loadu_si512(descriptor.data());
            NearestTwo best;
            auto third = best.secondDistance;
            for (std::uint32_t i = 0; i < descriptors.size(); ++i)
            {
                const auto target = _mm512_load_si512(descriptors[i].bytes.data());
                const auto diff = _mm512_xor_si512(query, target);
                const auto distance = static_cast<std::uint32_t>(_mm512_reduce_add_epi64(_mm512_popcnt_epi64(diff)));
                // The larger of this distance and the old second place is the
                // only new candidate for third. A tie there can change the runner-up id.
                third = std::min(third, std::max(distance, best.secondDistance));
                consider(best, i, distance);
            }
            tied = best.firstDistance == best.secondDistance || best.secondDistance == third;
            return best;
        }

        PLAMATCH_VPOPCNT void scanRows(const BinaryDescriptor& descriptor, const auto& descriptors,
                                       const std::uint32_t* indices, std::uint32_t count, std::uint8_t* visited,
                                       std::uint8_t stamp, NearestTwo& best, std::size_t& checked)
        {
            const auto query = _mm512_loadu_si512(descriptor.data());
            for (std::uint32_t i = 0; i < count; ++i)
            {
                const auto row = indices[i];
                if (visited[row] == stamp) continue;
                visited[row] = stamp;
                ++checked;
                const auto target = _mm512_load_si512(descriptors[row].bytes.data());
                const auto diff = _mm512_xor_si512(query, target);
                consider(best, row, static_cast<std::uint32_t>(_mm512_reduce_add_epi64(_mm512_popcnt_epi64(diff))));
            }
        }
#endif
    } // namespace

    struct Tree::Build
    {
        std::mt19937 rng;
        BatchRandom* batch;
        const ExecutionOptions& execution;
        std::vector<std::uint8_t> labels;
    };

    Tree::Tree(std::span<const BinaryDescriptor> descriptors, std::span<const std::size_t> rows, std::uint32_t seed,
               BatchRandom* batch, const ExecutionOptions& execution) : orderedDescent_(batch != nullptr)
    {
        detail::checkCancelled(execution);
        // HctFeatures limits rows to 100M. Eight permutations and all 4-way
        // nodes (at most 8 * (4N-1)/3) fit in 32 bits.
        if (rows.size() > 100'000'000) throw std::invalid_argument("too many HCT tree rows");
#if defined(PLAMATCH_X86_SIMD)
        if (detail::cpuFeatures().vectorPopcount) distance_ = vectorDistance;
#endif
        _descriptors.reserve(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i)
        {
            if (i % 16384 == 0) detail::checkCancelled(execution);
            _descriptors.push_back({descriptors[rows[i]]});
        }
        const auto n = static_cast<std::uint32_t>(rows.size());
        if (n < leafLimit)
        {
            _nodes.push_back({0, 0, n, 0});
            return;
        }
        _indices.resize(rows.size() * treeCount);
        _nodes.reserve(treeCount + n / 8);
        for (std::uint32_t tree = 0; tree < treeCount; ++tree)
        {
            detail::checkCancelled(execution);
            _nodes.push_back({0, tree * n, n, 0});
            std::iota(_indices.begin() + tree * n, _indices.begin() + (tree + 1) * n, 0U);
        }
        Build build{std::mt19937(seed), batch, execution, {}};
        for (std::uint32_t tree = 0; tree < treeCount; ++tree) split(tree, build, 0);
    }

    void Tree::split(std::uint32_t node_index, Build& build, int depth)
    {
        const auto node = _nodes[node_index];
        if (node.count < leafLimit || depth >= 64) return;
        detail::checkCancelled(build.execution);
        std::array<std::uint32_t, 4> centers{};
        auto* indices = _indices.data() + node.begin;
        for (std::size_t c = 0; c < 4; ++c)
        {
            bool accepted = false;
            for (int attempt = 0; attempt < 100 && !accepted; ++attempt)
            {
                // Both streams advance in the original depth-first order.
                const auto sample = build.batch ? static_cast<std::size_t>(build.batch->next() * 0x1p-31 * node.count)
                                                : build.rng() % node.count;
                centers[c] = indices[sample];
                accepted = true;
                for (std::size_t previous = 0; previous < c; ++previous)
                    accepted = accepted && _descriptors[centers[c]].bytes != _descriptors[centers[previous]].bytes;
            }
            if (!accepted) return;
        }
        auto& labels = build.labels;
        if (labels.size() < node.count) labels.resize(node.count);
#if defined(PLAMATCH_X86_SIMD)
        if (distance_ == vectorDistance)
            labelRows(_descriptors, indices, centers, labels.data(), node.count);
        else
#endif
        {
            for (std::uint32_t i = 0; i < node.count; ++i)
            {
                const auto& item = _descriptors[indices[i]].bytes;
                // Use the centre id as a tie breaker, including equidistant descriptors.
                const auto a = 4 * distance_(item, _descriptors[centers[0]].bytes);
                const auto b = 4 * distance_(item, _descriptors[centers[1]].bytes) + 1;
                const auto c = 4 * distance_(item, _descriptors[centers[2]].bytes) + 2;
                const auto d = 4 * distance_(item, _descriptors[centers[3]].bytes) + 3;
                labels[i] = static_cast<std::uint8_t>(std::min(std::min(a, b), std::min(c, d)) % 4);
            }
        }
        const auto children = static_cast<std::uint32_t>(_nodes.size());
        _nodes[node_index].child = children;
        // Preserve the original swaps, including the order of displaced rows.
        // Partition the suffix before descending so all children share one label buffer.
        std::uint32_t begin = 0;
        for (std::uint32_t c = 0; c < 4; ++c)
        {
            // The last centre owns the remaining suffix.
            std::uint32_t end = c == 3 ? node.count : begin;
            if (c != 3)
            {
                for (auto i = begin; i < node.count; ++i)
                {
                    // The prefix is final, so only the displaced label is still needed.
                    const bool matches = labels[i] == c;
                    const auto dest = matches ? end : i;
                    std::swap(indices[i], indices[dest]);
                    labels[i] = labels[dest];
                    end += matches;
                }
            }
            _nodes.push_back({centers[c], node.begin + begin, end - begin, 0});
            begin = end;
        }
        for (std::uint32_t c = 0; c < 4; ++c) split(children + c, build, depth + 1);
    }

    struct Tree::Scratch
    {
        // Guided ordering compares only the distance and uses different tie rules.
        // Reserve storage only for the traversal this tree uses.
        std::vector<std::pair<std::uint32_t, std::uint32_t>> pending;
        std::vector<std::uint64_t> queue;
        std::vector<std::uint8_t> visited;
        std::uint8_t generation = 0;

        void reset()
        {
            pending.clear();
            queue.clear();
            // One byte per descriptor. Clear old stamps before reusing generation 1.
            if (++generation == 0)
            {
                std::fill(visited.begin(), visited.end(), std::uint8_t{0});
                ++generation;
            }
        }
    };

    void Tree::visitLeaf(const BinaryDescriptor& descriptor, const Node& leaf, Scratch& scratch,
                         NearestTwo& result, std::size_t& checked) const
    {
#if defined(PLAMATCH_X86_SIMD)
        if (distance_ == vectorDistance)
            return scanRows(descriptor, _descriptors, _indices.data() + leaf.begin, leaf.count, scratch.visited.data(),
                            scratch.generation, result, checked);
#endif
        for (auto i = leaf.begin; i < leaf.begin + leaf.count; ++i)
        {
            const auto row = _indices[i];
            if (scratch.visited[row] == scratch.generation) continue;
            scratch.visited[row] = scratch.generation;
            ++checked;
            consider(result, row, distance_(descriptor, _descriptors[row].bytes));
        }
    }

    std::vector<NearestTwo> Tree::search(std::span<const BinaryDescriptor> queries, std::span<const std::size_t> rows,
                                         const ExecutionOptions& execution) const
    {
        std::vector<NearestTwo> result(rows.size());
        if (_descriptors.empty() || rows.empty()) return result;
        detail::checkCancelled(execution);
        const auto checks = std::min(checkBudget, _descriptors.size());
        // Limit extra visit tables to 32 MiB even for very asymmetric sets.
        const auto extra = (32 * 1024 * 1024) / _descriptors.size();
        const auto grain = std::max<std::size_t>(32, 32768 / checks);
        const auto workers = rows.size() < 2 * grain ? 1 : std::max<std::size_t>(1,
            std::min<std::size_t>({32, std::thread::hardware_concurrency(), rows.size() / grain, 1 + extra}));
        detail::parallelRows(rows.size(), workers, [&](std::size_t, std::size_t begin, std::size_t end)
        {
            Scratch scratch;
            if (_nodes.front().child)
            {
                scratch.visited.resize(_descriptors.size());
                if (orderedDescent_) scratch.pending.reserve(128);
                else scratch.queue.reserve(128);
            }
            for (auto i = begin; i < end; ++i)
            {
                detail::checkCancelled(execution);
                const auto& descriptor = queries[rows[i]];
#if defined(PLAMATCH_X86_SIMD)
                // A budget covering the whole set gives an exact answer. Tree
                // order matters only if a returned rank ties another distance.
                if (_descriptors.size() <= checks && distance_ == vectorDistance)
                {
                    bool tied;
                    const auto best = scanAll(descriptor, _descriptors, tied);
                    if (!tied || !_nodes.front().child)
                    {
                        result[i] = best;
                        continue;
                    }
                }
#endif
                if (!_nodes.front().child)
                {
                    // The first root is already a leaf. It exhausts the budget in input order.
                    for (std::uint32_t j = 0; j < _descriptors.size(); ++j)
                        consider(result[i], j, distance_(descriptor, _descriptors[j].bytes));
                    continue;
                }
                scratch.reset();
                result[i] = orderedDescent_ ? queryBatch(descriptor, scratch, checks) : query(descriptor, scratch, checks);
            }
        });
        return result;
    }

    NearestTwo Tree::queryBatch(const BinaryDescriptor& descriptor, Scratch& scratch, std::size_t checks) const
    {
        // Descend to one leaf of each tree before revisiting alternate branches.
        // At equal Hamming distances, insertion stays put and removal picks the
        // left child. This keeps the finite search budget portable across STLs.
        auto& heap = scratch.pending;
        const auto insert = [&](std::uint32_t distance, std::uint32_t node)
        {
            auto i = heap.size();
            heap.emplace_back();
            while (i && heap[(i - 1) / 2].first > distance)
            {
                heap[i] = heap[(i - 1) / 2];
                i = (i - 1) / 2;
            }
            heap[i] = {distance, node};
        };
        const auto pop = [&]()
        {
            const auto node = heap.front().second;
            const auto last = heap.back();
            heap.pop_back();
            if (!heap.empty())
            {
                std::size_t i = 0;
                while (2 * i + 1 < heap.size())
                {
                    auto child = 2 * i + 1;
                    if (child + 1 < heap.size() && heap[child + 1].first < heap[child].first)
                        ++child;
                    if (last.first < heap[child].first)
                        break;
                    heap[i] = heap[child];
                    i = child;
                }
                heap[i] = last;
            }
            return node;
        };
        NearestTwo result;
        std::size_t checked = 0;
        for (std::uint32_t root = 0; checked < checks && (root < treeCount || !heap.empty());)
        {
            auto node = root < treeCount ? root++ : pop();
            while (const auto first = _nodes[node].child)
            {
                std::array<std::uint32_t, 4> distances{};
                for (std::uint32_t i = 0; i < 4; ++i)
                    distances[i] = distance_(descriptor, _descriptors[_nodes[first + i].center].bytes);
                const auto minimum = std::min_element(distances.begin(), distances.end());
                const auto best = static_cast<std::uint32_t>(minimum - distances.begin());
                for (std::uint32_t i = 0; i < 4; ++i)
                    if (i != best)
                        insert(distances[i], first + i);
                node = first + best;
            }
            visitLeaf(descriptor, _nodes[node], scratch, result, checked);
        }
        return result;
    }

    NearestTwo Tree::query(const BinaryDescriptor& descriptor, Scratch& scratch, std::size_t checks) const
    {
        auto& pending = scratch.queue;
        // Root priorities are (0, 0..7). They precede every child, even a
        // perfect centre match. Avoid pushing and popping them for each query.
        NearestTwo result;
        std::size_t examined = 0;
        std::uint32_t tree = 0;
        // The finite budget is checked only between leaves, including the full final leaf.
        while (examined < checks && (tree < treeCount || !pending.empty()))
        {
            std::uint32_t next;
            if (tree < treeCount)
                next = tree++;
            else
            {
                std::pop_heap(pending.begin(), pending.end(), std::greater<>{});
                next = static_cast<std::uint32_t>(pending.back());
                pending.pop_back();
            }
            const auto& node = _nodes[next];
            if (!node.child)
            {
                visitLeaf(descriptor, node, scratch, result, examined);
                continue;
            }
            for (std::uint32_t c = 0; c < 4; ++c)
            {
                const auto& child = _nodes[node.child + c];
                if (!child.count) continue;
                const std::uint64_t distance = distance_(descriptor, _descriptors[child.center].bytes);
                // The unsigned packed key compares by distance, then by node id.
                pending.push_back((distance << 32) | (node.child + c));
                std::push_heap(pending.begin(), pending.end(), std::greater<>{});
            }
        }
        return result;
    }
} // namespace plamatch::hct_detail
