#pragma once

#include "plasfm/bundle/frame_bundle.hpp"

namespace plasfm::bundle::detail
{

enum class CalibrationStage { Growth, Full };

bool compatibleSensors(const placamera::FramePinholeNumericState& a,
                       const placamera::FramePinholeNumericState& b);

FrameBundleResult adjustFrames(const std::vector<ImageInput>& images,
                               const std::vector<TrackInput>& tracks,
                               const FrameBundleOptions& options, CalibrationStage stage);

struct TrialQuality
{
    std::size_t points = 0;
    double accuracy = 0;
    double worstCameraRms = 0;
};

// The growth stage uses the sensor gate. Once the block is registered,
// refinement additionally uses the empirical residual distribution.
std::vector<PointResult> growStructure(const std::vector<ImageInput>& images,
                                       const std::vector<TrackInput>& visible,
                                       const std::vector<PointResult>& previous,
                                       TrialQuality* quality = nullptr);

} // namespace plasfm::bundle::detail
