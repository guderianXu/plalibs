#pragma once

#include "plasfm/problem.hpp"

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace plasfm::components
{

struct SimilarityCorrespondence
{
    EntityId id = 0;
    std::array<double, 3> source{};
    std::array<double, 3> target{};
    double weight = 1; ///< Positive inverse-variance weight.
};

struct SimilarityTransform
{
    double scale = 1.0;
    /** Row-major rotation mapping source vectors into target vectors. */
    std::array<double, 9> rotation{{1.0, 0.0, 0.0,
                                     0.0, 1.0, 0.0,
                                     0.0, 0.0, 1.0}};
    std::array<double, 3> translation{};

    std::array<double, 3> apply(const std::array<double, 3>& point) const noexcept;
    /** Map a camera center and its camera-to-world rotation into the target frame. */
    placamera::Pose applyPose(const placamera::Pose& pose, const placamera::FrameId& targetFrame) const;
};

struct SimilarityFitResult
{
    bool succeeded = false;
    SimilarityTransform transform;
    double rms = 0.0;
    std::string message;
    double shapeRatio = 0; ///< Second / first singular value of centered cross-covariance.
};

/** Weighted least-squares proper similarity from at least three non-collinear correspondences. */
SimilarityFitResult fitSimilarity(const std::vector<SimilarityCorrespondence>& correspondences,
                                   std::size_t minimumCorrespondences = 3);

} // namespace plasfm::components
