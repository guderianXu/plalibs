#pragma once

#include "plasfm/sfm.hpp"

namespace plasfm::detail
{
bool validPolicy(const QualityPolicy& policy);
ReconstructionQuality measureQuality(const Problem& input, const std::vector<CameraResult>& cameras,
                                     const std::vector<PointResult>& points, const QualityPolicy& policy);
void assess(const Problem& input, Result& result, const Options& options, AttemptMethod method);
} // namespace plasfm::detail
