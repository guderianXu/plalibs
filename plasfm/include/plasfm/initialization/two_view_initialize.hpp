#pragma once

#include "plasfm/initialization/initial_pair.hpp"
#include "plasfm/problem.hpp"
#include "plasfm/callbacks.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace plasfm::initialization
{

struct PairTrialOptions
{
    /** Positive enables truncated quadratic support and a direction-only scale gauge in BA. */
    double robustThresholdPixels = 0;
    Callbacks callbacks;
};

enum class TwoViewStatus
{
    Success,
    InvalidInput,
    UnsupportedCameraModel,
    InsufficientCorrespondences,
    Degenerate,
};

struct TwoViewResult
{
    TwoViewStatus status = TwoViewStatus::InvalidInput;
    EntityId pairId = 0;
    EntityId firstImageId = 0;
    EntityId secondImageId = 0;
    std::optional<placamera::Pose> firstPose;
    std::optional<placamera::Pose> secondPose;
    std::size_t cheiralityInliers = 0;
    std::vector<EntityId> acceptedMatchIds;
    std::string message;
    /** Greatest cheirality count over pose branches, before robust pixel gating. */
    std::size_t positiveDepth = 0;
    bool evaluatedPose = false;

    bool succeeded() const noexcept
    {
        return status == TwoViewStatus::Success && firstPose.has_value() && secondPose.has_value();
    }
};

/**
 * Estimate a central frame-camera relative pose from a selected verified pair.
 *
 * Verified matches are already expected to be geometrically filtered by the
 * caller. The initializer uses a deterministic calibrated five-point solver,
 * evaluates the standard pose branches by positive depth, and leaves RANSAC
 * and outlier rejection to the upstream matching stage. An eight-point path
 * remains as a guarded fallback for numerical degeneracy with larger inputs.
 */
TwoViewResult initializeTwoView(const Problem& problem, const InitialPairCandidate& pair,
                                const PairTrialOptions& trial = {});

} // namespace plasfm::initialization
