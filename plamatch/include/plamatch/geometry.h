#pragma once

#include <optional>

#include "plamatch/features.h"

namespace plamatch
{
    enum class GeometryModel { Homography, Fundamental, Essential };

    /// Pinhole intrinsics for undistorted pixel coordinates, with zero skew.
    struct CameraIntrinsics
    {
        double fx, fy, cx, cy;
    };

    struct GeometryOptions
    {
        GeometryModel model = GeometryModel::Fundamental;
        double threshold = 1.5; ///< Pixels. Forward transfer error for H, Sampson distance for F/E.
        double confidence = 0.999;
        std::size_t maxIterations = 2000;
        std::size_t minInliers = 0; ///< 0 uses the solver minimum (4 for H, 8 for F/E).
        std::uint32_t seed = 42;
        bool localOptimization = true; ///< Refit and resample the current consensus.
        std::optional<CameraIntrinsics> firstCamera, secondCamera; ///< Required for E only.
        std::stop_token cancellation;
    };

    struct GeometryResult
    {
        bool success = false;
        /// Row-major. H maps first to second. For F/E, x2^T M x1 = 0 in pixel/calibrated coordinates.
        std::array<double, 9> matrix{};
        std::vector<Match> inliers;
        std::vector<std::size_t> inputIndices; ///< Original match index for each inlier.
        std::size_t candidateCount = 0; ///< Distinct detector pairs considered by RANSAC.
        std::size_t iterations = 0;
    };

    /// Deterministic CPU RANSAC. Use the detector IDs from extraction, or assign one ID per physical point.
    /// Insufficient or degenerate input returns success=false. Invalid options/rows throw invalid_argument.
    GeometryResult verifyGeometry(std::span<const Keypoint> first, std::span<const Keypoint> second,
                                  std::span<const Match> matches, const GeometryOptions& options = {});
} // namespace plamatch
