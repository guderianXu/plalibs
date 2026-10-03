#pragma once

#include "plasfm/problem.hpp"
#include "plasfm/result.hpp"

#include <cstddef>
#include <unordered_map>
#include <vector>

namespace plasfm::components
{

/** Deterministic image connected components before any Sim(3) merge. */
struct GraphResult
{
    std::vector<ComponentResult> components;
    /** Maps each input image ID to its component ID. */
    std::unordered_map<EntityId, EntityId> imageToComponent;
    /** Maps each track ID to the component containing its observed images. */
    std::unordered_map<EntityId, EntityId> trackToComponent;
};

GraphResult buildImageComponents(const std::vector<ImageInput>& images,
                                 const std::vector<TrackInput>& tracks);

} // namespace plasfm::components
