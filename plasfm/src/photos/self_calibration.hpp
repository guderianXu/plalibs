#pragma once

#include "plasfm/photos.hpp"

namespace plasfm::photos
{
// Tracks refer to unposed same-size frames. No camera or calibration input.
PhotoCalibration estimateFocal(std::span<const TrackInput> tracks, std::size_t width,
                               std::size_t height, const Callbacks& callbacks);
} // namespace plasfm::photos
