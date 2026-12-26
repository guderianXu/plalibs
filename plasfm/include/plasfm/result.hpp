#pragma once

#include "plasfm/callbacks.hpp"
#include "plasfm/problem.hpp"

#include <array>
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

struct Result
{
    Status status = Status::Failed;
    std::optional<EntityId> initialPairId;
    std::vector<CameraResult> cameras;
    std::vector<TrackResult> tracks;
    std::vector<PointResult> points;
    std::vector<ComponentResult> components;
    std::vector<Diagnostic> diagnostics;
    /** For raw tracks the seed is a pair of image IDs, with no upstream pair ID. */
    std::optional<std::array<EntityId, 2>> initialImageIds;
    /** Track IDs admitted by fresh triangulation before final frame BA.
     * Only populated when initializeFromTracks is enabled. */
    std::vector<EntityId> assembledTrackIds;

    /** True for a complete reconstruction. Check status to accept PartialSuccess. */
    bool succeeded() const noexcept
    {
        return status == Status::Success;
    }
};

} // namespace plasfm
