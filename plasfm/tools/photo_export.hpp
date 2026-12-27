#pragma once

#include "plasfm/photos.hpp"

namespace plasfm::tools
{
const char* focalSource(FocalSource source);
const char* statusName(Status status);
void exportDiagnostics(const std::filesystem::path& directory, const PhotoResult& run,
                       std::span<const Photo> photos);
void exportPhotos(const std::filesystem::path& directory, const PhotoResult& run);
} // namespace plasfm::tools
