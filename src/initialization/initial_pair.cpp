#include "plasfm/initialization/initial_pair.hpp"

#include <algorithm>
#include <tuple>

namespace plasfm::initialization
{

std::optional<InitialPairCandidate> selectInitialPair(const std::vector<VerifiedPair>& pairs)
{
    std::optional<InitialPairCandidate> best;
    for (const VerifiedPair& pair : pairs)
    {
        InitialPairCandidate candidate{
            pair.id, pair.firstImageId, pair.secondImageId, pair.inliers.size()};
        if (!best || candidate.inlierCount > best->inlierCount ||
            (candidate.inlierCount == best->inlierCount &&
             std::tie(candidate.firstImageId, candidate.secondImageId, candidate.pairId) <
                 std::tie(best->firstImageId, best->secondImageId, best->pairId)))
        {
            best = candidate;
        }
    }
    return best;
}

} // namespace plasfm::initialization
