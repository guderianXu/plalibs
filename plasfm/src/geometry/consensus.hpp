#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace plasfm::geometry::detail
{

// Use the same reproducible minimal-sample sequence for calibrated five-point
// estimation and resection, independent of the standard library distribution.
class SampleSequence
{
public:
    explicit SampleSequence(std::uint64_t seed)
        : state_(std::max<std::uint64_t>(1, seed % modulus)) {}

    // The caller has already rejected populations smaller than N.
    template <std::size_t N>
    std::array<std::size_t, N> draw(std::size_t population)
    {
        std::array<std::size_t, N> indices{};
        for (auto it = indices.begin(); it != indices.end(); ++it)
        {
            do
            {
                state_ = 16807 * state_ % modulus;
                *it = static_cast<std::size_t>(state_ % population);
            }
            while (std::find(indices.begin(), it, *it) != it);
        }
        return indices;
    }

private:
    static constexpr std::uint64_t modulus = 2147483647;
    std::uint64_t state_;
};

struct ConsensusLevels
{
    static constexpr std::size_t count = 10;
    using Counts = std::array<std::size_t, count>;

    explicit ConsensusLevels(double base)
    {
        for (auto& gate : tolerance)
        {
            gate = base;
            base *= 0.75;
        }
    }

    void add(Counts& counts, double squaredError) const
    {
        for (std::size_t i = 0; i < count && squaredError < tolerance[i] * tolerance[i]; ++i)
            ++counts[i];
    }

    // Do not starve a small consensus. On larger sets use the tightest
    // gate retaining at least half of the broad level's best support.
    std::size_t select(const Counts& best) const
    {
        std::size_t i = 0;
        if (best[0] > 64)
            while (i + 1 < count && best[i + 1] * 2 >= best[0])
                ++i;
        return i;
    }

    std::array<double, count> tolerance{};
};

} // namespace plasfm::geometry::detail
