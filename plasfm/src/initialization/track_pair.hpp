#pragma once

#include "plasfm/problem.hpp"
#include "plasfm/result.hpp"

#include <placamera/frame_camera.h>
#include <plamatrix/dense/matrix.h>

namespace plasfm::initialization::detail
{

struct TrackPair
{
    placamera::Pose secondPose;
    std::size_t support;
};

std::vector<placamera::Pose> relativePoses(const plamatrix::Matrix3d& essential,
                                          const placamera::FrameId& frame);

// Both cameras have been reset to the origin. Each track is restricted to
// these two images, in the same order as the arguments.
std::optional<TrackPair> estimateTrackPair(const ImageInput& first, const ImageInput& second,
                                           const std::vector<TrackInput>& tracks, std::uint64_t seed,
                                           bool unknownFocal, const Callbacks& callbacks,
                                           RegistrationFailure& failure);

} // namespace plasfm::initialization::detail
