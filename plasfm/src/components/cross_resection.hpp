#pragma once

#include "plasfm/components/sim3_fit.hpp"
#include "plasfm/sfm.hpp"

#include <placamera/frame_camera.h>
#include <map>
#include <unordered_map>

namespace plasfm::components::detail
{
using Frame = placamera::FramePinholeModel;
using Vec = placamera::Vector3;
using Observations = std::unordered_map<EntityId, const Observation*>;

struct Model
{
    EntityId id = 0;
    std::map<EntityId, CameraResult> cameras;
    std::map<EntityId, PointResult> points;

    explicit Model(const Result& r)
    {
        for (const auto& c : r.cameras)
            if (c.registered && c.pose)
                cameras.emplace(c.imageId, c);
        for (const auto& p : r.points)
            points.emplace(p.id, p);
        if (!cameras.empty())
            id = cameras.begin()->first;
    }
};

bool reliableDepth(const Model& model, const PointResult& point,
                   const Observations& observations, double maxCosine, const Model* side = nullptr);

struct CrossResection
{
    SimilarityTransform transform;
    // Each landmark is independently reconstructed on just one side.
    // The only new BA observation is the one from the opposite camera.
    std::vector<const Observation*> forward, reverse;
    std::size_t forwardTotal = 0, reverseTotal = 0;
    bool reverseAnchor = false;

    bool supported(std::size_t left, std::size_t right) const
    {
        const auto anchor = reverseAnchor ? right : left;
        const auto other = reverseAnchor ? left : right;
        return anchor >= 6 && other >= 3 &&
               2 * anchor > (reverseAnchor ? reverseTotal : forwardTotal) &&
               2 * (left + right) > forwardTotal + reverseTotal;
    }
    // Disjoint two-view tracks are reserved for independent verification.
    std::vector<std::array<const Observation*, 2>> checks;
};

std::optional<CrossResection> crossResection(const Model& target, const Model& source,
    const std::vector<TrackInput>& tracks, const Observations& observations, const QualityPolicy& policy,
    const Callbacks& callbacks, ComponentMerge& report);

bool verifyCrossResection(const Model& joined, const CrossResection& fit,
                          const QualityPolicy& policy, ComponentMerge& report,
                          const Callbacks& callbacks);
} // namespace plasfm::components::detail
