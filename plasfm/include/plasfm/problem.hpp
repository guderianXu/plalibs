#pragma once

#include <placamera/model.h>
#include <plabundle/constraints.h>

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace plasfm
{

using EntityId = std::uint64_t;

struct ImageInput
{
    EntityId id = 0;
    placamera::ImageId sourceId;
    placamera::RasterModelPtr camera;
    EntityId calibrationGroupId = 0; ///< Zero denotes the default shared sensor.
};

struct Observation
{
    EntityId id = 0;
    EntityId imageId = 0;
    EntityId trackId = 0;
    placamera::ImageCoordinate pixel;
    double scale = 1.0;
    std::optional<std::array<std::uint8_t, 3>> color;
};

struct TrackInput
{
    EntityId id = 0;
    std::vector<Observation> observations;
};

struct VerifiedMatch
{
    EntityId id = 0;
    EntityId firstObservationId = 0;
    EntityId secondObservationId = 0;
};

struct VerifiedPair
{
    EntityId firstImageId = 0;
    EntityId secondImageId = 0;
    std::vector<VerifiedMatch> inliers;
    EntityId id = 0;
};

/** A verified observation correspondence between independently reconstructed components. */
struct ComponentTie
{
    EntityId id = 0;
    EntityId firstObservationId = 0;
    EntityId secondObservationId = 0;
};

struct PointSeed
{
    EntityId trackId = 0;
    std::array<double, 3> point{};
};

struct PointConstraint
{
    EntityId trackId = 0;
    std::array<double, 3> point{};
    double sigmaMeters = 1.0e-3;
    double weight = 1.0;
};

struct ScaleBar
{
    EntityId firstTrackId = 0;
    EntityId secondTrackId = 0;
    double distanceMeters = 0;
    double sigmaMeters = 1;
    double weight = 1;
};

struct PosePrior
{
    EntityId imageId = 0;
    plabundle::CameraPosePrior prior;
};

/** World-frame constraints on supplied camera poses. Track IDs refer to
 * input tracks or the minimum observation ID of a verified-pair track. */
struct Constraints
{
    std::vector<EntityId> fixedCameraIds;
    std::vector<PointSeed> fixedPoints;
    std::vector<PointConstraint> pointConstraints;
    std::vector<PosePrior> posePriors;
    std::vector<ScaleBar> scaleBars;

    bool empty() const noexcept
    {
        return fixedCameraIds.empty() && fixedPoints.empty() && pointConstraints.empty() &&
               posePriors.empty() && scaleBars.empty();
    }
};

struct Problem
{
    std::vector<ImageInput> images;
    std::vector<Observation> observations;
    std::vector<VerifiedPair> verifiedPairs;
    std::vector<TrackInput> tracks;
    std::vector<ComponentTie> componentTies;
    Constraints constraints;
    /** Optional initialized structure in the supplied pose frame. Not a constraint. */
    std::vector<PointSeed> pointSeeds;
};

bool validate(const Problem& problem, std::vector<struct Diagnostic>* diagnostics = nullptr);

} // namespace plasfm
