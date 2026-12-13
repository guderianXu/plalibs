#include "plasfm/initialization/initial_pair.hpp"

namespace plasfm::initialization
{

bool initialPairScoreBetter(const InitialPairScore& left,
                            const InitialPairScore& right) noexcept
{
    if (left.alignedCameraCount != right.alignedCameraCount)
    {
        return left.alignedCameraCount > right.alignedCameraCount;
    }
    if (left.pointCountTier != right.pointCountTier)
    {
        return left.pointCountTier > right.pointCountTier;
    }
    if (left.accuracyTier != right.accuracyTier)
    {
        return left.accuracyTier > right.accuracyTier;
    }
    if (left.reprojectionError != right.reprojectionError)
    {
        return left.reprojectionError < right.reprojectionError;
    }
    if (left.accuracy != right.accuracy)
    {
        return left.accuracy > right.accuracy;
    }
    if (left.pointCount != right.pointCount)
    {
        return left.pointCount > right.pointCount;
    }
    if (left.firstImageId != right.firstImageId)
    {
        return left.firstImageId > right.firstImageId;
    }
    return left.secondImageId > right.secondImageId;
}

InitialPairScore initialPairPrescore(const VerifiedPair& pair) noexcept
{
    InitialPairScore score;
    // A verified pair starts with exactly two candidate cameras.  The trial
    // evaluator will replace this with the number that actually remains
    // aligned after registration and BA.
    score.alignedCameraCount = 2;
    score.pointCount = static_cast<std::uint32_t>(pair.inliers.size());
    score.pointCountTier = score.pointCount >= 100 ? 1 : 0;
    score.firstImageId = pair.firstImageId;
    score.secondImageId = pair.secondImageId;
    return score;
}

std::optional<InitialPairCandidate> selectInitialPair(const std::vector<VerifiedPair>& pairs)
{
    std::optional<InitialPairCandidate> best;
    InitialPairScore bestScore;
    for (const VerifiedPair& pair : pairs)
    {
        InitialPairCandidate candidate{
            pair.id, pair.firstImageId, pair.secondImageId, pair.inliers.size()};
        const InitialPairScore score = initialPairPrescore(pair);
        if (!best || initialPairScoreBetter(score, bestScore))
        {
            best = candidate;
            bestScore = score;
        }
    }
    return best;
}

} // namespace plasfm::initialization
