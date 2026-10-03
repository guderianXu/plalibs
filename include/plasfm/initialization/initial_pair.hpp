#pragma once

#include "plasfm/problem.hpp"

#include <cstddef>
#include <optional>
#include <vector>

namespace plasfm::initialization
{

struct InitialPairCandidate
{
    EntityId pairId = 0;
    EntityId firstImageId = 0;
    EntityId secondImageId = 0;
    std::size_t inlierCount = 0;
};

/** Select the deterministic bootstrap pair from already verified image pairs. */
std::optional<InitialPairCandidate> selectInitialPair(const std::vector<VerifiedPair>& pairs);

} // namespace plasfm::initialization
