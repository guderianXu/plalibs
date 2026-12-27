#pragma once

#include "plasfm/callbacks.hpp"

#include <placamera/frame_camera.h>

#include <optional>
#include <span>

namespace plasfm::initialization::detail
{
struct BearingPair
{
    placamera::Vector3 a, b;
};

// The first frame is at the origin. Signed inverse depths are temporary
// variables here only. Scene construction still requires positive depth.
std::optional<placamera::Pose> refineRelativePose(const placamera::Pose& initial,
                                                  std::span<const BearingPair> bearings,
                                                  const placamera::FramePinholeModel& first,
                                                  const placamera::FramePinholeModel& second,
                                                  const Callbacks& callbacks = {});

std::size_t parallaxSupport(const placamera::Pose& pose, std::span<const BearingPair> bearings,
                            const placamera::FramePinholeModel& first,
                            const placamera::FramePinholeModel& second);
} // namespace plasfm::initialization::detail
