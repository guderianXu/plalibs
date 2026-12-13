#pragma once

#include "plasfm/problem.hpp"
#include "plasfm/result.hpp"

#include <cstddef>
#include <optional>
#include <vector>

namespace plasfm::registration
{

struct ResectionObservation
{
    EntityId trackId = 0;
    placamera::GroundCoordinate point;
    placamera::ImageCoordinate pixel;
};

struct ResectionOptions
{
    std::size_t minimumCorrespondences = 6;
    double maximumReprojectionErrorPixels = 2.0;
};

struct ResectionResult
{
    Status status = Status::Failed;
    std::optional<placamera::Pose> pose;
    std::vector<EntityId> acceptedTrackIds;
    std::vector<Diagnostic> diagnostics;

    bool succeeded() const noexcept
    {
        return status == Status::Success && pose.has_value();
    }
};

/**
 * Deterministic central-camera resection from already verified 3D/2D tracks.
 * RANSAC and correspondence matching remain outside PlaSFM; every supplied
 * correspondence is consumed by this linear initialization and checked by
 * reprojection afterwards.
 */
ResectionResult estimateFramePose(const ImageInput& image,
                                  const std::vector<ResectionObservation>& observations,
                                  const ResectionOptions& options = {});

} // namespace plasfm::registration
