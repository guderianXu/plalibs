#include "plasfm/registration/incremental.hpp"
#include "next_pose.hpp"
#include "evidence.hpp"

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

namespace
{

template <typename Visit>
void visitCorrespondences(const std::vector<TrackInput>& tracks,
                          const std::vector<PointResult>& points,
                          Visit visit)
{
    std::unordered_map<EntityId, const PointResult*> pointsByTrack;
    pointsByTrack.reserve(points.size());
    for (const PointResult& point : points)
    {
        pointsByTrack.emplace(point.id, &point);
    }

    for (const TrackInput& track : tracks)
    {
        const auto point = pointsByTrack.find(track.id);
        if (point == pointsByTrack.end())
        {
            continue;
        }
        for (const Observation& observation : track.observations)
        {
            visit(observation, *point->second);
        }
    }
}

} // namespace

ResectionResult registerNextImage(const ImageInput& image,
                                  const std::vector<TrackInput>& tracks,
                                  const std::vector<PointResult>& points,
                                  const ResectionOptions& options)
{
    std::vector<ResectionObservation> observations;
    visitCorrespondences(tracks, points, [&](const Observation& obs, const PointResult& point) {
        if (obs.imageId == image.id)
            observations.push_back({point.id, point.position, obs.pixel});
    });
    return estimateFramePose(image, observations, options);
}

std::optional<detail::NextPose> detail::selectNextPose(
    const std::vector<ImageInput>& images,
    const std::vector<TrackInput>& tracks,
    const std::vector<PointResult>& points,
    const std::unordered_set<EntityId>& registered,
    bool allowSparseRecovery, const Callbacks& callbacks, std::vector<RegistrationFailure>* failures)
{
    std::unordered_map<EntityId, std::vector<ResectionObservation>> byImage;
    visitCorrespondences(tracks, points, [&](const Observation& obs, const PointResult& point) {
        if (!registered.contains(obs.imageId))
            byImage[obs.imageId].push_back({point.id, point.position, obs.pixel});
    });

    // The raw overlap bounds the possible inlier count. Once even that
    // bound loses to the best pose, no later image can win this round.
    std::vector<const ImageInput*> candidates;
    for (const auto& image : images)
        if (byImage.contains(image.id))
            candidates.push_back(&image);
    std::sort(candidates.begin(), candidates.end(), [&](const auto* a, const auto* b) {
        return incrementalCandidateBetter({a->id, byImage.at(a->id).size()},
                                          {b->id, byImage.at(b->id).size()});
    });
    if (failures)
    {
        failures->clear();
        for (const auto& image : images)
            if (!registered.contains(image.id) && byImage[image.id].size() < 5)
                failures->push_back(evidence(image, byImage.at(image.id), 5));
    }
    std::optional<NextPose> best;
    std::size_t completed = 0;
    for (const auto* image : candidates)
    {
        const auto& observations = byImage.at(image->id);
        if (best && !incrementalCandidateBetter({image->id, observations.size()},
                                                {best->imageId, best->support}))
            break;
        ResectionOptions options;
        if (observations.size() < options.minimumCorrespondences)
        {
            // A sparse bridge needs two checks in addition to the P3P
            // triple. Do not weaken the gate on a larger, inconsistent set.
            if (!allowSparseRecovery || observations.size() < 5)
                break;
            options.minimumCorrespondences = 5;
        }
        if (!callbacks.report(Stage::Registration, WorkUnit::Resections, completed, candidates.size()))
            return std::nullopt;
        options.callbacks = callbacks;
        const auto estimate = estimateFramePose(*image, observations, options);
        ++completed;
        if (callbacks.cancelled())
            return std::nullopt;
        if (failures && !estimate.succeeded())
            failures->push_back(evidence(*image, observations, options.minimumCorrespondences, &estimate));
        const auto support = estimate.acceptedTrackIds.size();
        if (estimate.succeeded() && estimate.pose &&
            (!best || incrementalCandidateBetter({image->id, support}, {best->imageId, best->support})))
            best = NextPose{image->id, *estimate.pose, support};
    }
    callbacks.report(Stage::Registration, WorkUnit::Resections, completed, candidates.size());
    return best;
}

} // namespace plasfm::registration
