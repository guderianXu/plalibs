#pragma once

#include "plamatch/guided_hct.h"
#include "../geometry_fit.h"

#if defined(PLAMATCH_HAS_PLAMATRIX)
#include <mutex>
#include <plamatrix/tensor/tensor.h>
#if __has_include(<plamatrix/tensor/ops/hct_guided.h>)
#include <plamatrix/tensor/ops/hct_guided.h>
#endif
#endif

namespace plamatch::hct_detail
{
    // Private additive feedback stream. Forest builds must not depend on the
    // platform's RAND_MAX or on the order in which worker threads query trees.
    class BatchRandom
    {
    public:
        BatchRandom()
        {
            table_[0] = 1;
            for (std::size_t i = 1; i < table_.size(); ++i)
                table_[i] = static_cast<std::uint32_t>((16807ULL * table_[i - 1]) % 2147483647ULL);
            for (int i = 0; i < 310; ++i)
                next();
        }

        std::uint32_t next()
        {
            table_[head_] += table_[tail_];
            const auto value = table_[head_] >> 1;
            head_ = (head_ + 1) % table_.size();
            tail_ = (tail_ + 1) % table_.size();
            return value;
        }

    private:
        std::array<std::uint32_t, 31> table_{};
        std::size_t head_ = 3, tail_ = 0;
    };

    GuidedHctIndex extractLevels(const GrayImage& image, const GuidedHctOptions& options);
#if defined(PLAMATCH_HAS_PLAMATRIX)
    struct GuidedLayout
    {
        std::vector<std::int32_t> rows, starts, sourceCells;
        std::vector<unsigned char> used;
        bool deviceGrid = false;
        std::size_t sourceStep, sourceColumns, targetStep, targetColumns, targetRows;
    };
    struct GuidedPlan
    {
        std::vector<std::array<std::int32_t, 6>> ranges;
#ifdef PLAMATRIX_TENSOR_HCT_GRID_API
        std::vector<std::array<float, 4>> cells;
        plamatrix::HctGuidedGrid grid{};
#endif
    };
#ifdef PLAMATRIX_TENSOR_HCT_GRID_API
    GuidedPlan gridGuided(const GuidedHctIndex& target, const GuidedLayout& from, const GuidedLayout& to,
                          std::span<const geometry_detail::Pair> seeds, const ExecutionOptions& execution);
#endif
    struct GuidedResident;
    struct GuidedCache
    {
        std::mutex mutex;
        std::shared_ptr<const GuidedResident> input;
        std::size_t builds = 0;
    };
    struct GuidedAccess
    {
        static GuidedCache& cache(const GuidedHctIndex& image);
        static void preloadSeeds(const GuidedHctIndex& image, const plamatrix::Tensor& descriptors,
                                 const ExecutionOptions& execution);
    };
    using GuidedRanges = std::vector<std::array<std::int32_t, 6>>;
    GuidedLayout layoutGuided(const GuidedHctIndex& image, const ExecutionOptions& execution);
    GuidedRanges planGuided(const GuidedHctIndex& query, const GuidedHctIndex& target,
                            const GuidedLayout& from, const GuidedLayout& to,
                            std::span<const geometry_detail::Pair> seeds, const ExecutionOptions& execution);
    void preloadGuided(const GuidedHctIndex& image, const plamatrix::Tensor& descriptors,
                       std::span<const std::int64_t> rows, std::span<const std::int64_t> seeds,
                       const ExecutionOptions& execution);
    std::vector<GuidedHctResult> matchTensorPairs(std::span<const GuidedHctIndex* const> images,
        std::span<const std::array<std::size_t, 2>> pairs, const MatchOptions& options, std::size_t maxInFlight);
#endif
    void mergeGuided(MatchResult& out);
    // Each output contains an occupied cell within four grid steps, or counts.size().
    std::vector<std::size_t> nearestSeedCells(std::span<const std::size_t> counts, std::size_t columns,
                                              std::span<const unsigned char> mask = {});
} // namespace plamatch::hct_detail
