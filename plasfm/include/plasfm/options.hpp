#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <plabundle/options.h>

namespace plasfm
{

enum class NumericBackend
{
    Automatic,
    Cpu,
};

/** Quality gates on unweighted pixel errors of published observations.
 * Set an upper limit to +infinity to disable that check. */
struct QualityPolicy
{
    double maximumPointMeanPixels = 3.0;
    double maximumRmsPixels = std::numeric_limits<double>::infinity();
    double maximumP95Pixels = std::numeric_limits<double>::infinity();
    double minimumMedianParallaxDegrees = 0.0;
    std::size_t minimumInliersPerCamera = 1;
    double inlierThresholdPixels = 3.0;
    double robustPairThresholdPixels = 3.0; ///< Triangulation gate for the second attempt only.
    bool retryVerifiedPairs = true;
    /** Try pixel-scored pair initialization if a fixed-calibration track solve fails. */
    bool retryFixedTracks = true;
};

enum class PoseMode
{
    Automatic,   ///< Preserve existing input selection and initializeFromTracks.
    Unposed,     ///< Ignore input poses and initialize from verified pairs or tracks.
    Known,       ///< Triangulate and adjust structure with all input poses fixed.
    RefineInput, ///< Start BA from supplied poses, honoring fixed cameras and priors.
};

enum class IntrinsicPolicy
{
    Automatic, ///< Preserve the legacy stage flags.
    Fixed,     ///< Never change calibration, including trials and retries.
    Adaptive,  ///< Select supported shared parameters during adjustment.
    Mask,      ///< Optimize only the named shared parameters.
};

struct Options
{
    std::uint64_t randomSeed = 0;
    std::size_t threadCount = 1;
    bool deterministic = true;
    NumericBackend numericBackend = NumericBackend::Automatic;
    int bundleMaxIterations = 20;
    bool refineCameraPose = true;
    /** On the unposed track path, try full shared frame calibration
     * (f, cx, cy, k1-k3, p1-p2) for final BA after adaptive growth.
     * A failed solve retries the last adaptive model with a diagnostic. */
    bool refineSharedIntrinsics = false;
    bool enableBundlePointFilter = false;
    /** Estimate poses and one shared perspective calibration from unposed
     * feature tracks. The input poses are ignored. Requires a connected
     * set of global-shutter frames and enables staged adaptive BA. */
    bool initializeFromTracks = false;
    /** Treat input intrinsics as an approximate initialization on the raw
     * track path. Allow focal adjustment as soon as the seed pair grows. */
    bool refineFocalDuringRegistration = false;
    QualityPolicy quality;
    IntrinsicPolicy intrinsicPolicy = IntrinsicPolicy::Automatic;
    plabundle::IntrinsicParameterMask intrinsicMask{};
    PoseMode poseMode = PoseMode::Automatic;
};

} // namespace plasfm
