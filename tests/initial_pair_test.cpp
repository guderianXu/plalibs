#include "plasfm/initialization/initial_pair.hpp"

#include <cassert>

int main()
{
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
    assert(selected->pairId == 8);
    assert(selected->inlierCount == 6);

    assert(!plasfm::initialization::selectInitialPair({}).has_value());
    return 0;
}
