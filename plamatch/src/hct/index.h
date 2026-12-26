#pragma once

#include <limits>
#include <span>

#include "plamatch/hct.h"

namespace plamatch::hct_detail
{
    class BatchRandom;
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
        Tree(std::span<const BinaryDescriptor> descriptors, std::span<const std::size_t> rows, std::uint32_t seed,
             BatchRandom* batch = nullptr, const ExecutionOptions& execution = {});
        std::vector<NearestTwo> search(std::span<const BinaryDescriptor> queries, std::span<const std::size_t> rows,
                                       const ExecutionOptions& execution) const;

    private:
        struct Node
        {
            std::uint32_t center = 0, begin = 0, count = 0, child = 0;
        };
        // One cache line per descriptor, also safe for aligned 512-bit loads.
        struct alignas(64) StoredDescriptor
        {
            BinaryDescriptor bytes;
        };
        struct Build;
        struct Scratch;
        NearestTwo query(const BinaryDescriptor& descriptor, Scratch& scratch, std::size_t checks) const;
        void split(std::uint32_t node, Build& build, int depth);
        void visitLeaf(const BinaryDescriptor& descriptor, const Node& leaf, Scratch& scratch,
                       NearestTwo& result, std::size_t& checked) const;
        NearestTwo queryBatch(const BinaryDescriptor& descriptor, Scratch& scratch, std::size_t checks) const;
        bool orderedDescent_ = false;
        decltype(&hammingDistance) distance_ = hammingDistance;
        std::vector<StoredDescriptor> _descriptors;
        std::vector<std::uint32_t> _indices;
        std::vector<Node> _nodes;
    };

    std::vector<Match> filterLocal(const HctFeatures& first,
                                   const HctFeatures& second,
                                   const std::vector<Match>& matches,
                                   const ExecutionOptions& execution);
} // namespace plamatch::hct_detail
