#pragma once

#include "plasfm/sfm.hpp"

namespace plasfm::detail
{
void assessCalibration(const Problem& input, Result& result, const Options& options, bool aggregate);
void includePhotoEvidence(Result& result, FocalSource source, std::size_t consensusPairs);
}
