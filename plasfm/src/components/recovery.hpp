#pragma once

#include "plasfm/sfm.hpp"

namespace plasfm::components::detail
{
Result recover(const Problem& input, const std::vector<TrackInput>& tracks,
               const Options& options, const Callbacks& callbacks, Result primary);
}
