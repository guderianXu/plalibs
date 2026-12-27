#pragma once

#include "plasfm/callbacks.hpp"
#include "plasfm/problem.hpp"

#include <array>
#include <plabundle/options.h>
#include <placamera/calibration.h>
#include <optional>
#include <string>
#include <vector>

namespace plasfm
{

enum class Status
{
    Success,
    InvalidInput,
    UnsupportedCameraModel,
    Cancelled,
    Failed,
    NotImplemented,
    /** Usable geometry was published before the full reconstruction completed. */
    PartialSuccess,
    /** Candidate geometry is available for inspection but failed quality policy. */
    QualityRejected,
};

struct Diagnostic
{
    DiagnosticSeverity severity = DiagnosticSeverity::Info;
    std::string code;
    std::string message;
};

/** Published camera state for one input image.
 *
 * The model is kept as the PLA camera abstraction so callers can consume the
 * same camera implementation without a plasfm-specific compatibility layer.
 */
struct CameraResult
{
    EntityId imageId = 0;
    placamera::RasterModelPtr model;
    std::optional<placamera::Pose> pose;
    /** True when this camera was registered into its reconstruction component's gauge. */
    bool registered = false;
    EntityId componentId = 0; ///< Local coordinate system. Zero for a pending view.
    plabundle::IntrinsicParameterMask effectiveIntrinsicMask{}; ///< This sensor in this component.
};

/** Published reconstructed point and its stable observation membership. */
struct PointResult
{
    EntityId id = 0;
    placamera::GroundCoordinate position;
    std::vector<EntityId> observationIds;
    /** An unresolved bridge can have an independent point in each local
     * model. The pair (componentId, id) identifies the published point. */
    EntityId componentId = 0;
};

/** Published feature track before/alongside point filtering. */
struct TrackResult
{
    EntityId id = 0;
    std::vector<EntityId> observationIds;
};

/** Published connected component membership. */
struct ComponentResult
{
    EntityId id = 0;
    std::vector<EntityId> imageIds;
    std::vector<EntityId> pointIds;
};

struct CameraQuality
{
    EntityId imageId = 0;
    bool registered = false;
    std::size_t observations = 0;
    std::size_t inliers = 0;
    double rmsPixels = 0;
    double medianPixels = 0;
    double p95Pixels = 0;
    /** Median of the best triangulation angle involving this camera at each point. */
    double medianParallaxDegrees = 0;
    std::size_t inputObservations = 0;
};

struct ReconstructionQuality
{
    bool accepted = false;
    std::size_t registeredCameras = 0;
    std::size_t points = 0;
    std::size_t projections = 0;
    std::size_t invalidProjections = 0;
    double pointMeanPixels = 0; ///< Average of per-point mean Euclidean errors.
    double rmsPixels = 0;       ///< RMS over observations, without scale weights.
    double medianPixels = 0;
    double p95Pixels = 0;
    double medianParallaxDegrees = 0; ///< Median of maximum triangulation angles per point.
    std::vector<CameraQuality> cameras;
    std::vector<std::string> rejectionReasons;
};

enum class StructureStage { Local, Assembled, Final };

struct StructureReport
{
    StructureStage stage;
    ReconstructionQuality quality;
    std::vector<EntityId> addedTrackIds;
    std::vector<EntityId> removedTrackIds;
    bool selected = false;
    plabundle::IntrinsicParameterMask effectiveIntrinsicMask{};
};

/** PlaBundle's native quality gate, distinct from unweighted pixel statistics. */
struct BundleRejection
{
    double meanTrackRmsBefore = 0;
    double meanTrackRmsAfter = 0;
    int optimizedTracks = 0;
    int totalTracks = 0;
    std::size_t refinementPass = 0;
    std::optional<StructureStage> stage;
    std::string reason;
};

enum class AttemptMethod { Original, RobustPair, UnposedTracks, KnownPoses, RobustTracks, Components };

enum class FocalSource { Unavailable, Provided, Geometry, DiagonalPrior };
enum class FocalConfidence { Unavailable, Low, Conditional, Supported };
enum class FocalObservability { NotTested, Weak, Supported };

/** Geometry and optimization evidence, not a statistical confidence interval.
 * One report per calibrated group in each independent coordinate system. */
struct CalibrationReport
{
    EntityId groupId = 0, componentId = 0;
    std::vector<EntityId> imageIds;
    FocalSource source = FocalSource::Unavailable;
    FocalConfidence confidence = FocalConfidence::Unavailable;
    FocalObservability observability = FocalObservability::NotTested;
    double initialFocalPixels = 0;
    double finalFocalPixels = 0;
    double relativeDrift = 0; ///< Signed change relative to the starting focal.
    double medianParallaxDegrees = 0;
    double maxAxisDeviationDegrees = 0; ///< Compared with the first camera in this group.
    double thicknessRatio = 0; ///< Smallest/largest principal spread of component landmarks.
    plabundle::IntrinsicParameterMask effectiveIntrinsicMask{};
    bool distortionReleased = false;
    std::vector<std::string> reasons;
    placamera::FrameCalibration initialCalibration, finalCalibration;
    /** Released distortion coefficients at their PlaBundle bounds, in the
     * same parameter order and tangential convention as effectiveIntrinsicMask. */
    plabundle::IntrinsicParameterMask atLimitMask{};
};

enum class RegistrationStage { Initialization, Correspondences, Triangulation, Resection, BundleAdjustment, Quality };

struct MatchNeighbor
{
    EntityId imageId = 0;
    std::size_t sharedTracks = 0;
    bool registered = false;
};

/** Last non-speculative registration pass. Missing PnP evidence is not a zero-inlier fit. */
struct RegistrationFailure
{
    EntityId imageId = 0;
    RegistrationStage stage = RegistrationStage::Initialization;
    std::string reason;
    std::size_t rawCorrespondences = 0;
    std::size_t independentCorrespondences = 0;
    std::size_t minimumCorrespondences = 0;
    bool resectionAttempted = false;
    std::size_t geometricInliers = 0;
    std::size_t positiveDepth = 0;
    std::size_t finalSharedTracks = 0; ///< Recounted separately after filtering and BA.
    std::vector<MatchNeighbor> neighbors;
    /** Present for a failed two-view seed. Its inlier and depth counts describe
     * the seed, while the 2D-3D fields remain zero until a resection pass. */
    std::optional<EntityId> seedPartnerId;
    std::size_t seedMatches = 0;
};

struct ComponentMerge
{
    EntityId targetId = 0, sourceId = 0;
    std::size_t sharedTracks = 0;
    std::size_t reliablePairs = 0;
    std::size_t inliers = 0;
    bool accepted = false;
    std::string reason;
    /** Fallback evidence when common 3D landmarks cannot determine a similarity.
     * Forward uses source points and target pixels. Reverse swaps the roles.
     * Holdout tracks participate in neither fitting nor joint BA. */
    std::size_t forwardInliers = 0, reverseInliers = 0;
    std::size_t holdoutTracks = 0, holdoutInliers = 0;
    std::optional<EntityId> forwardImageId, reverseImageId;
    std::size_t forwardCorrespondences = 0, reverseCorrespondences = 0;
    /** Index 0 checks the forward image against other source views. Index 1
     * does the reverse. Counts reflect the most recent verification pass. */
    std::array<std::size_t, 2> holdoutTestedBySide{}, holdoutPassedBySide{};
};

/** Exclusive wall time on the calling thread, with child operations charged separately. */
struct StageWork
{
    std::size_t calls = 0;
    std::size_t items = 0; ///< Input tracks, correspondences or pair matches processed.
    std::size_t iterations = 0; ///< Reported BA iterations.
    double seconds = 0;
    double longestSeconds = 0;
};

struct AttemptWork
{
    bool retry = false;
    double elapsedSeconds = 0;
    StageWork initialPairs;
    StageWork resections;
    StageWork structure;
    StageWork trialBundle;
    StageWork growthBundle;
    StageWork localBundle;
    StageWork finalBundle;
    StageWork componentMerges; ///< One call per tested model pair, excluding resection and BA.
};

struct AttemptReport
{
    AttemptMethod method = AttemptMethod::Original;
    Status status = Status::Failed;
    bool selected = false;
    std::optional<EntityId> initialPairId;
    std::optional<std::array<EntityId, 2>> initialImageIds;
    ReconstructionQuality quality;
    std::vector<Diagnostic> diagnostics;
    plabundle::IntrinsicParameterMask effectiveIntrinsicMask{};
    std::vector<StructureReport> structureHistory;
    std::optional<StructureStage> rejectedStructureStage;
    std::vector<BundleRejection> bundleRejections;
    /** Present for a solve inside an independently reconstructed component. */
    std::optional<EntityId> componentId;
    std::vector<RegistrationFailure> registrationFailures;
    AttemptWork work;
    std::vector<CalibrationReport> calibrationGroups;
};

struct Result
{
    Status status = Status::Failed;
    std::optional<EntityId> initialPairId;
    std::vector<CameraResult> cameras;
    std::vector<TrackResult> tracks;
    std::vector<PointResult> points;
    std::vector<ComponentResult> components;
    std::vector<Diagnostic> diagnostics;
    /** Seed image IDs for both verified pairs and raw tracks. */
    std::optional<std::array<EntityId, 2>> initialImageIds;
    /** Track IDs admitted by fresh triangulation before final frame BA.
     * Only populated when initializeFromTracks is enabled. */
    std::vector<EntityId> assembledTrackIds;

    ReconstructionQuality quality;
    std::vector<AttemptReport> attempts;
    std::vector<StructureReport> structureHistory;
    /** Last rejected BA or publication gate, even when a local result was retained. */
    std::optional<StructureStage> rejectedStructureStage;
    std::vector<BundleRejection> bundleRejections;
    plabundle::IntrinsicParameterMask effectiveIntrinsicMask{};

    std::vector<RegistrationFailure> registrationFailures;
    std::vector<ComponentMerge> componentMerges;
    std::vector<CalibrationReport> calibrationGroups;

    /** True for a complete reconstruction. Check status to accept PartialSuccess. */
    bool succeeded() const noexcept
    {
        return status == Status::Success;
    }
};

} // namespace plasfm
