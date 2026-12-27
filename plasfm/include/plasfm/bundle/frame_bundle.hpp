#pragma once

#include "plasfm/problem.hpp"
#include "plasfm/result.hpp"

#include <plabundle/options.h>
#include <placamera/frame_numeric_state.h>

#include <array>
#include <cstddef>
#include <map>
#include <optional>
#include <vector>

namespace plasfm::bundle
{

using FrameBundlePointSeed = PointSeed;
using FrameBundlePointConstraint = PointConstraint;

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
    /** Keep the baseline length fixed but refine its direction and the
     * second camera's rotation in a purely image-based adjustment. */
    bool refineScaleCameraPose = false;
    /** Supply the previously accepted parameters to enable adaptive shared
     * calibration. This takes precedence over refineSharedIntrinsics. BA
     * tests f, cx, cy, k1-k3 and p1-p2 with transition priors. All images
     * in each group must share a perspective calibration. */
    std::optional<plabundle::IntrinsicParameterMask> adaptiveCalibrationMask;
    /** Hard selection. Mutually exclusive with adaptiveCalibrationMask. */
    std::optional<plabundle::IntrinsicParameterMask> intrinsicMask;
    Callbacks callbacks;
    /** Positive selects Huber loss on the observation residuals. */
    double huberScalePixels = 0;
    /** Let PlaBundle complete the gauge around the supplied metric constraints. */
    bool automaticGauge = false;
    std::vector<PosePrior> posePriors;
    std::vector<ScaleBar> scaleBars;
    std::map<EntityId, plabundle::IntrinsicParameterMask> intrinsicGroupMasks;
};

struct FrameBundleResult
{
    Status status = Status::Failed;
    std::vector<placamera::FramePinholeNumericState> cameras;
    std::vector<PointResult> points;
    std::vector<Diagnostic> diagnostics;
    double initialCost = 0.0;
    double finalCost = 0.0;
    /** Parameters accepted by PlaBundle for the next adaptive solve. */
    plabundle::IntrinsicParameterMask committedCalibrationMask{};
    std::optional<BundleRejection> rejection;
    std::vector<EntityId> calibrationGroupIds; ///< Aligned with cameras.
    std::map<EntityId, plabundle::IntrinsicParameterMask> committedGroupMasks;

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

/**
 * Alternate frame BA with geometric filtering and multiview triangulation.
 * All images must already be registered perspective frames. Only active
 * tracks enter the first BA. Disjoint deferred tracks and previously rejected
 * tracks may enter later passes if all their observations agree.
 * Fixed or constrained tracks must start active. A rejected control point
 * fails the refinement so its constraint cannot silently disappear.
 *
 * Point IDs and observation membership are preserved for retained points.
 * The costs describe the last BA before filtering. Read the returned numeric
 * cameras for adjusted poses and calibration. No inputs are modified.
 */
FrameBundleResult refineFrameStructure(const std::vector<ImageInput>& images,
                                       const std::vector<TrackInput>& activeTracks,
                                       const std::vector<TrackInput>& deferredTracks,
                                       const FrameBundleOptions& options = {},
                                       std::size_t passes = 5);

} // namespace plasfm::bundle
