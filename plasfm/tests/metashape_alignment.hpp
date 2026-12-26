#pragma once

#include "plasfm/sfm.hpp"

#include <string>

int compareMetashape(const plasfm::Problem& input, const plasfm::Result& seed,
                     const plasfm::VerifiedPair& pair, const std::string& outputDirectory);

int compareRawMetashape(const std::string& reconstructionPath);
