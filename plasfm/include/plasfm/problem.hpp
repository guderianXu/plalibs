#pragma once

#include <placamera/model.h>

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

struct Problem
{
    std::vector<ImageInput> images;
    std::vector<Observation> observations;
    std::vector<VerifiedPair> verifiedPairs;
    std::vector<TrackInput> tracks;
    std::vector<ComponentTie> componentTies;
};

bool validate(const Problem& problem, std::vector<struct Diagnostic>* diagnostics = nullptr);

} // namespace plasfm
