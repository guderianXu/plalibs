#pragma once

#include "plasfm/problem.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace plasfm::initialization
{

/**
 * The score used by the current Align Photos initial-pair trial evaluator.
 *
 * The ordering is intentionally part of the public contract: it is a
 * lexicographic comparison with the same direction and final ID tie-break as
 * the existing reconstruction implementation.  `padding` fields and any
 * object representation are deliberately omitted from the API because they
 * never participate in the decision.
 */
struct InitialPairScore
{
    std::uint32_t alignedCameraCount = 0;
    std::int32_t pointCountTier = 0;
    std::int32_t accuracyTier = 0;
    double reprojectionError = std::numeric_limits<double>::infinity();
    double accuracy = 0.0;
    std::uint32_t pointCount = 0;
    EntityId firstImageId = 0;
    EntityId secondImageId = 0;
};

/** Return true when `left` wins the exact current score ordering. */
bool initialPairScoreBetter(const InitialPairScore& left,
                            const InitialPairScore& right) noexcept;

struct InitialPairCandidate
{
    EntityId pairId = 0;
    EntityId firstImageId = 0;
    EntityId secondImageId = 0;
    std::size_t inlierCount = 0;
};

/** Build the deterministic score available before a trial reconstruction. */
InitialPairScore initialPairPrescore(const VerifiedPair& pair) noexcept;

/** Select the deterministic bootstrap pair from already verified image pairs. */
std::optional<InitialPairCandidate> selectInitialPair(const std::vector<VerifiedPair>& pairs);

} // namespace plasfm::initialization
