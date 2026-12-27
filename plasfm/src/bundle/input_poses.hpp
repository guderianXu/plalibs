#pragma once

#include "plasfm/sfm.hpp"

namespace plasfm::bundle::detail
{
Result adjustInputPoses(const Problem& problem, const std::vector<TrackInput>& tracks,
                        const Options& options, const Callbacks& callbacks);

// Apply only the free similarity scale. Do not change shape or rotations.
void resolveScale(Result& result, const std::vector<ScaleBar>& bars);
} // namespace plasfm::bundle::detail
