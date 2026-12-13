#pragma once

#include <placamera/frame_camera.h>
#include <plamatrix/dense/matrix.h>

#include <array>
#include <vector>

namespace plasfm::initialization
{

/**
 * Solve the calibrated five-point essential constraints for one deterministic
 * five-match sample.  The caller is responsible for supplying geometrically
 * verified matches; this function performs no sampling or RANSAC.
 */
std::vector<plamatrix::Matrix3d> fivePointEssentialCandidates(
    const std::array<placamera::Vector3, 5>& first,
    const std::array<placamera::Vector3, 5>& second);

} // namespace plasfm::initialization
