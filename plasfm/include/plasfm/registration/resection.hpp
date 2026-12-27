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
    /** Four is the minimum for P3P plus an independent observation. */
    std::size_t minimumCorrespondences = 6;
    double maximumReprojectionErrorPixels = 2.0;
    Callbacks callbacks;
};

struct ResectionResult
{
    Status status = Status::Failed;
    std::optional<placamera::Pose> pose;
    std::vector<EntityId> acceptedTrackIds;
    std::vector<Diagnostic> diagnostics;
    std::size_t independentCorrespondences = 0;
    std::size_t geometricInliers = 0;
    std::size_t positiveDepth = 0;
    bool poseTested = false;

    bool succeeded() const noexcept
    {
        return status == Status::Success && pose.has_value();
    }
};

/**
 * Deterministic central-camera resection from already verified 3D/2D tracks.
 * Uses DLT when possible, then a bounded deterministic P3P search when needed.
 * Independent positive-depth measurements score the poses in pixel space.
 * Matching and pair verification remain upstream.
 */
ResectionResult estimateFramePose(const ImageInput& image,
                                  const std::vector<ResectionObservation>& observations,
                                  const ResectionOptions& options = {});

} // namespace plasfm::registration
