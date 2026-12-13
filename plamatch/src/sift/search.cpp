#include <algorithm>
#include <future>
#include <numeric>
#include <queue>
#include <thread>

#include "../common.h"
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

        // Contiguous, ordered partitions keep the exact reverse reduction stable on ties.
        std::size_t workers(std::size_t rows, std::size_t checks)
        {
            const auto grain = std::max<std::size_t>(16, 65536 / std::max<std::size_t>(checks, 1));
            return std::max<std::size_t>(1, std::min<std::size_t>({8, std::thread::hardware_concurrency(),
                                                                  rows / grain}));
        }

        template<class F>
        void parallelRows(std::size_t rows, std::size_t count, const F& run)
        {
            std::vector<std::future<void>> tasks;
            for (std::size_t w = 1; w < count; ++w)
                tasks.push_back(std::async(std::launch::async, run, w, rows * w / count, rows * (w + 1) / count));
            run(0, 0, rows / count);
            for (auto& task : tasks)
                task.get();
        }

        void exact(Rows a, Rows b, std::vector<Nearest>& forward, std::vector<Nearest>& reverse,
                   const ExecutionOptions& execution)
        {
            auto count = workers(a.size(), b.size());
            // Cap extra reverse buffers at 32 MiB even for very asymmetric feature sets.
            if (!reverse.empty())
                count = std::min(count, 1 + (32 * 1024 * 1024 / sizeof(Nearest)) / b.size());
            std::vector<std::vector<Nearest>> partial(count - 1);
            for (auto& buffer : partial)
                buffer.resize(reverse.size());
            parallelRows(a.size(), count, [&](std::size_t w, std::size_t begin, std::size_t end)
            {
                auto& back = w ? partial[w - 1] : reverse;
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

        // Balanced kd-tree with a fixed candidate budget. Each descriptor occurs in one leaf.
        class KdTree
        {
            struct Node
            {
                std::size_t begin, end, left = 0, right = 0, axis = 0;
                double split = 0;
            };
            Rows data;
            std::vector<std::size_t> order;
            std::vector<Node> nodes;

            std::size_t build(std::size_t begin, std::size_t end, const ExecutionOptions& execution)
            {
                detail::checkCancelled(execution);
                const auto id = nodes.size();
                nodes.push_back({begin, end});
                if (end - begin <= 16)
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
            KdTree(Rows rows, const ExecutionOptions& execution) : data(rows), order(rows.size())
            {
                std::iota(order.begin(), order.end(), std::size_t{0});
                build(0, rows.size(), execution);
            }

            Nearest query(const SiftDescriptor& row, std::size_t checks) const
            {
                using Branch = std::pair<double, std::size_t>;
                std::priority_queue<Branch, std::vector<Branch>, std::greater<>> pending;
                pending.emplace(0, 0);
                Nearest result;
                while (checks && !pending.empty())
                {
                    auto [bound, id] = pending.top();
                    pending.pop();
                    if (bound > result.second)
                        break;
                    // Max of plane distances is a lower bound even when a split axis repeats.
                    while (nodes[id].left)
                    {
                        const auto& n = nodes[id];
                        const double delta = row[n.axis] - n.split;
                        pending.emplace(std::max(bound, delta * delta), delta < 0 ? n.right : n.left);
                        id = delta < 0 ? n.left : n.right;
                    }
                    const auto& leaf = nodes[id];
                    for (auto i = leaf.begin; i < leaf.end && checks; ++i, --checks)
                        result.update(order[i], squaredL2(row, data[order[i]]));
                }
                return result;
            }
        };

        void indexed(Rows queries, Rows data, std::vector<Nearest>& result, const MatchOptions& options)
        {
            if (data.size() <= options.siftChecks)
            {
                std::vector<Nearest> unused;
                exact(queries, data, result, unused, options.execution);
                return;
            }
            const KdTree tree(data, options.execution);
            parallelRows(queries.size(), workers(queries.size(), options.siftChecks),
                         [&](std::size_t, std::size_t begin, std::size_t end)
            {
                for (auto i = begin; i < end; ++i)
                {
                    detail::checkCancelled(options.execution);
                    result[i] = tree.query(queries[i], options.siftChecks);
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
            indexed(a, b, forward, options);
            if (options.mutual)
                indexed(b, a, reverse, options);
        }
        return forward;
    }
} // namespace plamatch::sift_detail
