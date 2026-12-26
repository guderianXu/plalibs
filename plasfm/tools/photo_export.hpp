#pragma once

#include "plasfm/photos.hpp"

namespace plasfm::tools
{
const char* focalSource(FocalSource source);
void exportPhotos(const std::filesystem::path& directory, const PhotoResult& run);
} // namespace plasfm::tools
