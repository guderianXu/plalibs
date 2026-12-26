#include "plasfm/initialization/initial_pair.hpp"

#include <cassert>

int main()
{
    plasfm::initialization::InitialPairScore scoreA;
    scoreA.alignedCameraCount = 2;
    scoreA.reprojectionError = 0.25;
    scoreA.pointCount = 120;
    scoreA.pointCountTier = 1;
    scoreA.firstImageId = 4;
    scoreA.secondImageId = 8;
    plasfm::initialization::InitialPairScore scoreB = scoreA;
    scoreB.firstImageId = 5;
    assert(plasfm::initialization::initialPairScoreBetter(scoreB, scoreA));
    assert(!plasfm::initialization::initialPairScoreBetter(scoreA, scoreB));

    scoreB = scoreA;
    scoreB.reprojectionError = 0.5;
    assert(plasfm::initialization::initialPairScoreBetter(scoreA, scoreB));
    scoreB.alignedCameraCount = 3;
    assert(plasfm::initialization::initialPairScoreBetter(scoreB, scoreA));

    plasfm::VerifiedPair lower;
    lower.id = 20;
    lower.firstImageId = 2;
    lower.secondImageId = 3;
    lower.inliers.resize(4);

    plasfm::VerifiedPair tieLater;
    tieLater.id = 9;
    tieLater.firstImageId = 3;
    tieLater.secondImageId = 4;
    tieLater.inliers.resize(6);

    plasfm::VerifiedPair tieEarlier;
    tieEarlier.id = 8;
    tieEarlier.firstImageId = 1;
    tieEarlier.secondImageId = 5;
    tieEarlier.inliers.resize(6);

    const auto selected = plasfm::initialization::selectInitialPair({lower, tieLater, tieEarlier});
    assert(selected.has_value());
    // The current implementation resolves the final exact tie by descending
    // image IDs, so the pair (3, 4) beats (1, 5).
    assert(selected->pairId == 9);
    assert(selected->inlierCount == 6);

    assert(!plasfm::initialization::selectInitialPair({}).has_value());
    return 0;
}
