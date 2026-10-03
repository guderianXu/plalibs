#pragma once

#include "plasfm/initialization/initial_pair.hpp"
#include "plasfm/problem.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace plasfm::initialization
{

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

    bool succeeded() const noexcept
    {
        return status == TwoViewStatus::Success && firstPose.has_value() && secondPose.has_value();
    }
};

/**
 * Estimate a central frame-camera relative pose from a selected verified pair.
 *
 * Verified matches are already expected to be geometrically filtered by the
 * caller. This first implementation is deterministic and uses a normalized
 * eight-point essential estimate followed by the four standard pose branches;
 * five-point/RANSAC parity is a later migration step.
 */
TwoViewResult initializeTwoView(const Problem& problem, const InitialPairCandidate& pair);

} // namespace plasfm::initialization
