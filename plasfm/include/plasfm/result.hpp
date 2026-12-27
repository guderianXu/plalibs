#pragma once

#include "plasfm/callbacks.hpp"
#include "plasfm/problem.hpp"

#include <array>
#include <plabundle/options.h>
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
};

/** Published reconstructed point and its stable observation membership. */
struct PointResult
{
    EntityId id = 0;
    placamera::GroundCoordinate position;
    std::vector<EntityId> observationIds;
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

    /** True for a complete reconstruction. Check status to accept PartialSuccess. */
    bool succeeded() const noexcept
    {
        return status == Status::Success;
    }
};

} // namespace plasfm
