#pragma once

#include "plasfm/registration/resection.hpp"
#include "plasfm/result.hpp"

#include <cstddef>
#include <optional>
#include <unordered_set>
#include <vector>

namespace plasfm::registration
{

struct IncrementalCandidate
{
    EntityId imageId = 0;
    std::size_t support = 0;
};

/** The current insertion schedule: support descending, image ID descending. */
bool incrementalCandidateBetter(const IncrementalCandidate& left,
                                const IncrementalCandidate& right) noexcept;

std::optional<IncrementalCandidate>
selectNextImage(const std::vector<IncrementalCandidate>& candidates,
                const std::unordered_set<EntityId>& registeredImageIds);

/** Build 3D/2D resection correspondences from existing sparse points. */
ResectionResult registerNextImage(const ImageInput& image,
                                  const std::vector<TrackInput>& tracks,
                                  const std::vector<PointResult>& points,
                                  const ResectionOptions& options = {});

} // namespace plasfm::registration
