#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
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
    /** Absolute fractional focal change allowed at publication, e.g. 0.2 = 20%.
     * Reject the candidate rather than clamping the solved calibration. */
    double maximumRelativeFocalDrift = std::numeric_limits<double>::infinity();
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
    /** Estimate poses from unposed feature tracks. The input poses are
     * ignored. Use global-shutter perspective frames with compatible
     * calibration within each sensor group. */
    bool initializeFromTracks = false;
    /** Treat input intrinsics as an approximate initialization on the raw
     * track path. Allow focal adjustment as soon as the seed pair grows. */
    bool refineFocalDuringRegistration = false;
    QualityPolicy quality;
    IntrinsicPolicy intrinsicPolicy = IntrinsicPolicy::Automatic;
    plabundle::IntrinsicParameterMask intrinsicMask{};
    PoseMode poseMode = PoseMode::Automatic;
    /** Build additional local models on stalled unposed inputs. Merge only
     * after independent depth and bidirectional reprojection checks. */
    bool recoverComponents = false;
    /** In Mask mode these entries override intrinsicMask per sensor. IDs
     * refer to ImageInput::calibrationGroupId and need not be contiguous. */
    std::map<std::uint64_t, plabundle::IntrinsicParameterMask> intrinsicGroupMasks;
};

} // namespace plasfm
