#pragma once

#include "plasfm/components/sim3_fit.hpp"
#include "plasfm/sfm.hpp"

#include <limits>

namespace plasfm
{
struct WorldAlignmentOptions
{
    double maximumResidualMeters = std::numeric_limits<double>::infinity();
    double minimumShapeRatio = 1e-6; ///< Reject nearly collinear controls.
};

struct ControlResidual
{
    EntityId id = 0;
    bool cameraCenter = false;
    double weight = 0;
    double residualMeters = 0;
};

struct WorldAlignmentResult
{
    Status status = Status::Failed;
    components::SimilarityFitResult fit;
    std::vector<ControlResidual> references;
    std::vector<Diagnostic> diagnostics;
    /** Published only for an accepted alignment. Pass to run() in RefineInput mode. */
    std::optional<Problem> aligned;

    bool succeeded() const noexcept { return status == Status::Success && aligned.has_value(); }
};

/** Align one accepted free network with point controls and/or camera positions.
 * At least three non-collinear locations are needed. Rotation priors and scale
 * bars are kept for subsequent weighted BA but cannot locate the network.
 * The returned problem uses only the retained observations and world-frame seeds.
 */
WorldAlignmentResult alignFreeNetwork(const Problem& observations, const Result& network,
    const Constraints& controls, const placamera::FrameId& worldFrame,
    const WorldAlignmentOptions& options = {}, const Callbacks& callbacks = {});
} // namespace plasfm
