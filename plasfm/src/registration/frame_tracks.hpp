#pragma once

#include "plasfm/sfm.hpp"

namespace plasfm::registration::detail
{

Result reconstructTracks(const Problem& problem, const Options& options, const Callbacks& callbacks,
                         bool robustPair = false);

} // namespace plasfm::registration::detail
