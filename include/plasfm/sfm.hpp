#pragma once

#include "plasfm/callbacks.hpp"
#include "plasfm/options.hpp"
#include "plasfm/problem.hpp"
#include "plasfm/result.hpp"

namespace plasfm
{

Result run(const Problem& problem,
           const Options& options = {},
           const Callbacks& callbacks = {});

} // namespace plasfm
