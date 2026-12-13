#include <algorithm>
#include <array>
#include <functional>
#include <numeric>
#include <queue>
#include <utility>

#include "index.h"

namespace plamatch::hct_detail
{
    Tree::Tree(std::span<const BinaryDescriptor> descriptors, std::span<const std::size_t> rows, std::uint32_t seed)
    {
        for (const auto row : rows)
        {
            _descriptors.push_back(descriptors[row]);
        }
        _indices.resize(rows.size() * 8);
        for (std::size_t tree = 0; tree < 8; ++tree)
        {
            _nodes.push_back({0, tree * rows.size(), rows.size(), 0});
            std::iota(_indices.begin() + tree * rows.size(), _indices.begin() + (tree + 1) * rows.size(), 0);
        }
        std::mt19937 rng(seed);
        for (std::size_t tree = 0; tree < 8; ++tree)
        {
            split(tree, rng, 0);
        }
    }

    void Tree::split(std::size_t node_index, std::mt19937& rng, int depth)
    {
        const auto node = _nodes[node_index];
        if (node.count < 200 || depth >= 64)
        {
            return;
        }
        std::array<std::size_t, 4> centers{};
        for (std::size_t c = 0; c < 4; ++c)
        {
            bool accepted = false;
            for (int attempt = 0; attempt < 100 && !accepted; ++attempt)
            {
                // Raw engine modulo is deterministic across standard library implementations.
                centers[c] = _indices[node.begin + rng() % node.count];
                accepted = true;
                for (std::size_t previous = 0; previous < c; ++previous)
                {
                    accepted = accepted && _descriptors[centers[c]] != _descriptors[centers[previous]];
                }
            }
            if (!accepted)
            {
                return;
            }
        }
        std::vector<unsigned> labels(node.count);
        for (std::size_t i = 0; i < node.count; ++i)
        {
            auto distance = hammingDistance(_descriptors[_indices[node.begin + i]], _descriptors[centers[0]]);
            for (unsigned c = 1; c < 4; ++c)
            {
                const auto next = hammingDistance(_descriptors[_indices[node.begin + i]], _descriptors[centers[c]]);
                if (next < distance)
                {
                    distance = next;
                    labels[i] = c;
                }
            }
        }
        const auto children = _nodes.size();
        _nodes[node_index].child = children;
        _nodes.resize(children + 4);
        std::size_t begin = 0;
        for (unsigned c = 0; c < 4; ++c)
        {
            std::size_t end = begin;
            for (std::size_t i = 0; i < node.count; ++i)
            {
                if (labels[i] == c)
                {
                    std::swap(_indices[node.begin + i], _indices[node.begin + end]);
                    std::swap(labels[i], labels[end++]);
                }
            }
            _nodes[children + c] = {centers[c], node.begin + begin, end - begin, 0};
            split(children + c, rng, depth + 1);
            begin = end;
        }
    }

    NearestTwo Tree::query(const BinaryDescriptor& descriptor) const
    {
        using Branch = std::pair<std::uint32_t, std::size_t>;
        std::priority_queue<Branch, std::vector<Branch>, std::greater<Branch>> pending;
        for (std::size_t tree = 0; tree < 8; ++tree)
        {
            pending.push({0, tree});
        }
        // Scratch is query-thread local; generation avoids an O(N) clear per descriptor.
        thread_local std::vector<std::uint64_t> visited;
        thread_local std::uint64_t generation = 0;
        visited.resize(_descriptors.size(), 0);
        if (++generation == 0)
        {
            std::fill(visited.begin(), visited.end(), 0);
            ++generation;
        }
        NearestTwo result;
        std::size_t examined = 0;
        while (!pending.empty() && (examined < 1000 || result.secondDistance == 999))
        {
            const auto node = _nodes[pending.top().second];
            pending.pop();
            if (node.child != 0)
            {
                for (std::size_t c = 0; c < 4; ++c)
                {
                    const auto& child = _nodes[node.child + c];
                    if (child.count != 0)
                    {
                        pending.push({hammingDistance(descriptor, _descriptors[child.center]), node.child + c});
                    }
                }
                continue;
            }
            for (std::size_t offset = 0; offset < node.count; ++offset)
            {
                const auto index = _indices[node.begin + offset];
                if (visited[index] == generation)
                {
                    continue;
                }
                visited[index] = generation;
                ++examined;
                const auto distance = hammingDistance(descriptor, _descriptors[index]);
                if (distance < result.firstDistance)
                {
                    result.second = result.first;
                    result.secondDistance = result.firstDistance;
                    result.first = index;
                    result.firstDistance = distance;
                }
                else if (distance < result.secondDistance && index != result.first)
                {
                    result.second = index;
                    result.secondDistance = distance;
                }
            }
        }
        return result;
    }
} // namespace plamatch::hct_detail
