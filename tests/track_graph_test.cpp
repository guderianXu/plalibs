#include <plasfm/tracks/track_graph.hpp>

#include <cassert>
#include <string>

namespace
{

plasfm::Observation observation(plasfm::EntityId id,
                                plasfm::EntityId imageId,
                                double x)
{
    plasfm::Observation value;
    value.id = id;
    value.imageId = imageId;
    value.pixel.sample = x;
    value.pixel.line = x + 0.5;
    value.scale = 1.0;
    return value;
}

} // namespace

int main()
{
    const std::vector<plasfm::Observation> observations{
        observation(10, 1, 10.0),
        observation(20, 2, 20.0),
        observation(30, 3, 30.0),
    };
    const std::vector<plasfm::VerifiedPair> pairs{
        {1, 2, {{100, 10, 20}}},
        {2, 3, {{101, 20, 30}}},
    };

    const plasfm::TrackGraphResult result =
        plasfm::buildTrackGraph(observations, pairs);
    assert(result.succeeded());
    assert(result.tracks.size() == 1);
    assert(result.tracks.front().id == 10);
    assert(result.tracks.front().observations.size() == 3);
    assert(result.tracks.front().observations[0].id == 10);
    assert(result.tracks.front().observations[1].id == 20);
    assert(result.tracks.front().observations[2].id == 30);

    const std::vector<plasfm::Observation> conflicting{
        observation(10, 1, 10.0),
        observation(11, 1, 11.0),
        observation(20, 2, 20.0),
    };
    const std::vector<plasfm::VerifiedPair> conflictingPairs{
        {1, 2, {{100, 10, 20}}},
        {1, 2, {{101, 11, 20}}},
    };
    const plasfm::TrackGraphResult conflictResult =
        plasfm::buildTrackGraph(conflicting, conflictingPairs);
    assert(!conflictResult.succeeded());
    assert(!conflictResult.diagnostics.empty());
    assert(conflictResult.diagnostics.front().code == "track_image_conflict");
    return 0;
}
