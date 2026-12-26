#pragma once

#include "plamatch/guided_hct.h"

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
    // Each output contains an occupied cell within four grid steps, or counts.size().
    std::vector<std::size_t> nearestSeedCells(std::span<const std::size_t> counts, std::size_t columns);
} // namespace plamatch::hct_detail
