#pragma once

#include "plasfm/problem.hpp"
#include "plasfm/result.hpp"

#include <placamera/frame_numeric_state.h>

#include <cstddef>
#include <array>
#include <vector>

namespace plasfm::bundle
{

struct FrameBundlePointSeed
{
    EntityId trackId = 0;
    std::array<double, 3> point{};
};

struct FrameBundlePointConstraint
{
    EntityId trackId = 0;
    std::array<double, 3> point{};
    double sigmaMeters = 1.0e-3;
    double weight = 1.0;
};

struct FrameBundleOptions
{
    std::size_t anchorCameraIndex = 0;
    std::size_t scaleCameraIndex = 1;
    int maxIterations = 20;
    int threadCount = 1;
    bool refineCameraPose = true;
    bool refineSharedIntrinsics = false;
    bool enablePointFilter = false;
    /** Additional camera IDs whose poses stay fixed during this solve. */
    std::vector<EntityId> fixedCameraIds;
    /** Track IDs whose 3D positions stay fixed during this solve. */
    std::vector<EntityId> fixedTrackIds;
    /** Optional merged-SfM point positions used instead of re-triangulation. */
    std::vector<FrameBundlePointSeed> pointSeeds;
    /** Optional soft constraints for cross-component alignment points. */
    std::vector<FrameBundlePointConstraint> pointConstraints;
};

struct FrameBundleResult
{
    Status status = Status::Failed;
    std::vector<placamera::FramePinholeNumericState> cameras;
    std::vector<PointResult> points;
    std::vector<Diagnostic> diagnostics;
    double initialCost = 0.0;
    double finalCost = 0.0;

    bool succeeded() const noexcept
    {
        return status == Status::Success;
    }
};

/**
 * Run the frame-camera BA path owned by PlaBundle.
 *
 * This function only consumes verified tracks and already initialized camera
 * poses. It performs no feature matching or RANSAC. Unsupported camera models
 * are rejected explicitly instead of being converted to a pinhole model.
 */
FrameBundleResult solveFrameBundle(const std::vector<ImageInput>& images,
                                   const std::vector<TrackInput>& tracks,
                                   const FrameBundleOptions& options = {});

} // namespace plasfm::bundle
