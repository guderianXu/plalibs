#include "plasfm/registration/incremental.hpp"

#include <algorithm>
#include <unordered_map>

namespace plasfm::registration
{

bool incrementalCandidateBetter(const IncrementalCandidate& left,
                                const IncrementalCandidate& right) noexcept
{
    if (left.support != right.support)
    {
        return left.support > right.support;
    }
    return left.imageId > right.imageId;
}

std::optional<IncrementalCandidate>
selectNextImage(const std::vector<IncrementalCandidate>& candidates,
                const std::unordered_set<EntityId>& registeredImageIds)
{
    std::optional<IncrementalCandidate> best;
    for (const IncrementalCandidate& candidate : candidates)
    {
        if (registeredImageIds.contains(candidate.imageId))
        {
            continue;
        }
        if (!best || incrementalCandidateBetter(candidate, *best))
        {
            best = candidate;
        }
    }
    return best;
}

ResectionResult registerNextImage(const ImageInput& image,
                                  const std::vector<TrackInput>& tracks,
                                  const std::vector<PointResult>& points,
                                  const ResectionOptions& options)
{
    std::unordered_map<EntityId, const PointResult*> pointsByTrack;
    pointsByTrack.reserve(points.size());
    for (const PointResult& point : points)
    {
        pointsByTrack.emplace(point.id, &point);
    }

    std::vector<ResectionObservation> observations;
    for (const TrackInput& track : tracks)
    {
        const auto point = pointsByTrack.find(track.id);
        if (point == pointsByTrack.end())
        {
            continue;
        }
        for (const Observation& observation : track.observations)
        {
            if (observation.imageId == image.id)
            {
                observations.push_back({track.id, point->second->position, observation.pixel});
                break;
            }
        }
    }
    return estimateFramePose(image, observations, options);
}

} // namespace plasfm::registration
