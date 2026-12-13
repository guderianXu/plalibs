#pragma once

#include <limits>
#include <random>
#include <span>

#include "plamatch/hct.h"

namespace plamatch::hct_detail
{
    struct NearestTwo
    {
        std::size_t first = std::numeric_limits<std::size_t>::max();
        std::size_t second = std::numeric_limits<std::size_t>::max();
        std::uint32_t firstDistance = 999;
        std::uint32_t secondDistance = 999;
    };

    class Tree
    {
    public:
        Tree(std::span<const BinaryDescriptor> descriptors, std::span<const std::size_t> rows, std::uint32_t seed);
        NearestTwo query(const BinaryDescriptor& descriptor) const;

    private:
        struct Node
        {
            std::size_t center = 0, begin = 0, count = 0, child = 0;
        };
        void split(std::size_t node, std::mt19937& rng, int depth);
        std::vector<BinaryDescriptor> _descriptors;
        std::vector<std::size_t> _indices;
        std::vector<Node> _nodes;
    };

    std::vector<Match> filterLocal(const HctFeatures& first,
                                   const HctFeatures& second,
                                   const std::vector<Match>& matches,
                                   const ExecutionOptions& execution);
} // namespace plamatch::hct_detail
