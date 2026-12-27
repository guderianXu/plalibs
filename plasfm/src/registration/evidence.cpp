#include "evidence.hpp"

#include <algorithm>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace plasfm::registration::detail
{
RegistrationFailure seedFailure(const initialization::TwoViewResult& seed)
{
    RegistrationFailure failure;
    failure.positiveDepth = seed.positiveDepth;
    failure.geometricInliers = seed.cheiralityInliers;
    if (seed.status == initialization::TwoViewStatus::InsufficientCorrespondences)
        failure.reason = "insufficient_pair_matches";
    else if (!seed.evaluatedPose)
        failure.reason = "no_epipolar_consensus";
    else if (!seed.succeeded())
    {
        failure.stage = RegistrationStage::Triangulation;
        failure.reason = seed.positiveDepth < 5 ? "insufficient_positive_depth" : "insufficient_geometric_inliers";
    }
    else
    {
        failure.stage = RegistrationStage::BundleAdjustment;
        failure.reason = "seed_bundle_rejected";
    }
    return failure;
}

void completeFailures(const Problem& input, Result& result)
{
    std::unordered_set<EntityId> registered;
    for (const auto& camera : result.cameras)
        if (camera.registered)
            registered.insert(camera.imageId);
    if (registered.size() == input.images.size())
    {
        result.registrationFailures.clear();
        return;
    }
    std::map<EntityId, RegistrationFailure> pending;
    for (const auto& image : input.images)
        if (!registered.contains(image.id))
        {
            auto& f = pending[image.id];
            f.imageId = image.id;
            f.reason = "no_initial_pair";
            if (result.rejectedStructureStage || !result.bundleRejections.empty())
            {
                f.stage = RegistrationStage::BundleAdjustment;
                f.reason = "bundle_rejected";
            }
        }
    for (auto& f : result.registrationFailures)
        if (pending.contains(f.imageId))
            pending[f.imageId] = std::move(f);

    std::unordered_set<EntityId> points;
    for (const auto& p : result.points)
        points.insert(p.id);
    std::map<EntityId, std::map<EntityId, std::size_t>> shared;
    auto visit = [&](EntityId trackId, const std::vector<EntityId>& views) {
        for (auto id : views)
        {
            if (registered.contains(id))
                continue;
            auto& f = pending.at(id);
            f.finalSharedTracks += points.contains(trackId);
            for (auto other : views)
                if (id != other)
                    ++shared[id][other];
        }
    };
    for (auto& [id, f] : pending)
    {
        f.neighbors.clear();
        f.finalSharedTracks = 0;
    }
    std::vector<EntityId> views;
    if (!input.tracks.empty())
    {
        for (const auto& t : input.tracks)
        {
            views.clear();
            for (const auto& obs : t.observations)
                views.push_back(obs.imageId);
            visit(t.id, views);
        }
    }
    else
    {
        std::unordered_map<EntityId, EntityId> image;
        for (const auto& obs : input.observations)
            image.emplace(obs.id, obs.imageId);
        for (const auto& t : result.tracks)
        {
            views.clear();
            for (auto id : t.observationIds)
                views.push_back(image.at(id));
            visit(t.id, views);
        }
    }
    result.registrationFailures.clear();
    for (auto& [id, f] : pending)
    {
        const auto camera = std::find_if(result.quality.cameras.begin(), result.quality.cameras.end(),
            [id](const auto& c) { return c.imageId == id; });
        if (camera != result.quality.cameras.end() && !camera->inputObservations)
        {
            f.stage = RegistrationStage::Correspondences;
            f.reason = "no_input_observations";
        }
        for (const auto& [other, count] : shared[id])
            f.neighbors.push_back({other, count, registered.contains(other)});
        std::sort(f.neighbors.begin(), f.neighbors.end(), [](const auto& a, const auto& b) {
            if (a.registered != b.registered)
                return a.registered;
            return a.sharedTracks != b.sharedTracks ? a.sharedTracks > b.sharedTracks : a.imageId < b.imageId;
        });
        std::size_t active = 0, inactive = 0;
        std::erase_if(f.neighbors, [&](const auto& n) { return ++(n.registered ? active : inactive) > 3; });
        result.registrationFailures.push_back(std::move(f));
    }
}
} // namespace plasfm::registration::detail
