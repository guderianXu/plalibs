#include "plasfm/tracks/track_graph.hpp"

#include <algorithm>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace plasfm
{

namespace
{

struct DisjointSet
{
    explicit DisjointSet(std::size_t count)
        : parent(count), rank(count, 0), minimumObservationId(count), imageIds(count)
    {
        std::iota(parent.begin(), parent.end(), 0);
    }

    std::size_t find(std::size_t value)
    {
        if (parent[value] != value)
        {
            parent[value] = find(parent[value]);
        }
        return parent[value];
    }

    std::vector<std::size_t> parent;
    std::vector<unsigned char> rank;
    std::vector<EntityId> minimumObservationId;
    std::vector<std::unordered_set<EntityId>> imageIds;
};

void addError(TrackGraphResult& result, const char* code, const char* message)
{
    result.diagnostics.push_back({DiagnosticSeverity::Error, code, message});
}

} // namespace

TrackGraphResult buildTrackGraph(const std::vector<Observation>& observations,
                                 const std::vector<VerifiedPair>& verifiedPairs)
{
    TrackGraphResult result;
    std::unordered_map<EntityId, std::size_t> observationIndices;
    observationIndices.reserve(observations.size());

    DisjointSet sets(observations.size());
    for (std::size_t index = 0; index < observations.size(); ++index)
    {
        const Observation& observation = observations[index];
        if (observation.id == 0 || !observationIndices.emplace(observation.id, index).second)
        {
            addError(result, "duplicate_observation_id", "observation IDs must be non-zero and unique");
            continue;
        }
        sets.minimumObservationId[index] = observation.id;
        sets.imageIds[index].insert(observation.imageId);
    }

    for (const VerifiedPair& pair : verifiedPairs)
    {
        for (const VerifiedMatch& match : pair.inliers)
        {
            const auto first = observationIndices.find(match.firstObservationId);
            const auto second = observationIndices.find(match.secondObservationId);
            if (first == observationIndices.end() || second == observationIndices.end())
            {
                addError(result, "unknown_observation", "verified matches must reference known observations");
                continue;
            }

            const Observation& firstObservation = observations[first->second];
            const Observation& secondObservation = observations[second->second];
            if (firstObservation.imageId != pair.firstImageId ||
                secondObservation.imageId != pair.secondImageId ||
                firstObservation.imageId == secondObservation.imageId)
            {
                addError(result, "pair_observation_mismatch",
                         "verified match observations must belong to the ordered image pair");
                continue;
            }

            const std::size_t firstRoot = sets.find(first->second);
            const std::size_t secondRoot = sets.find(second->second);
            if (firstRoot == secondRoot)
            {
                if (first->second != second->second &&
                    firstObservation.imageId == secondObservation.imageId)
                {
                    addError(result, "track_image_conflict",
                             "a track cannot contain two observations from one image");
                }
                continue;
            }

            bool imageConflict = false;
            for (const EntityId imageId : sets.imageIds[firstRoot])
            {
                if (sets.imageIds[secondRoot].contains(imageId))
                {
                    imageConflict = true;
                    break;
                }
            }
            if (imageConflict)
            {
                addError(result, "track_image_conflict",
                         "a track cannot contain two observations from one image");
                continue;
            }

            std::size_t root = firstRoot;
            std::size_t child = secondRoot;
            if (sets.minimumObservationId[child] < sets.minimumObservationId[root])
            {
                std::swap(root, child);
            }
            sets.parent[child] = root;
            sets.minimumObservationId[root] =
                std::min(sets.minimumObservationId[root], sets.minimumObservationId[child]);
            sets.imageIds[root].insert(sets.imageIds[child].begin(), sets.imageIds[child].end());
        }
    }

    std::vector<std::size_t> roots;
    roots.reserve(observations.size());
    for (std::size_t index = 0; index < observations.size(); ++index)
    {
        if (sets.find(index) == index)
        {
            roots.push_back(index);
        }
    }
    std::sort(roots.begin(), roots.end(), [&sets](std::size_t first, std::size_t second) {
        return sets.minimumObservationId[first] < sets.minimumObservationId[second];
    });

    result.tracks.reserve(roots.size());
    for (const std::size_t root : roots)
    {
        TrackInput track;
        track.id = sets.minimumObservationId[root];
        for (std::size_t index = 0; index < observations.size(); ++index)
        {
            if (sets.find(index) == root)
            {
                Observation observation = observations[index];
                observation.trackId = track.id;
                track.observations.push_back(std::move(observation));
            }
        }
        result.tracks.push_back(std::move(track));
    }

    return result;
}

} // namespace plasfm
