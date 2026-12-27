#include "recovery.hpp"
#include "cross_resection.hpp"
#include "../quality.hpp"
#include "../work.hpp"
#include "../geometry/consensus.hpp"
#include "../bundle/policy.hpp"
#include "../bundle/frame_refinement.hpp"
#include "../registration/evidence.hpp"
#include "plasfm/components/sim3_fit.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <numeric>
#include <set>
#include <tuple>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace plasfm::components::detail
{
bool reliableDepth(const Model& model, const PointResult& point,
                   const Observations& observations, double maxCosine, const Model* side)
{
    std::vector<Vec> rays;
    for (const auto id : point.observationIds)
    {
        const auto view = observations.at(id)->imageId;
        if (side && !side->cameras.contains(view))
            continue;
        const auto& camera = model.cameras.at(view);
        auto v = point.position.position;
        for (std::size_t j = 0; j < 3; ++j)
            v[j] -= camera.pose->center[j];
        const double length = std::hypot(v[0], v[1], v[2]);
        if (!(length > 0))
            continue;
        for (double& x : v) x /= length;
        for (const auto& other : rays)
            if (std::abs(std::inner_product(v.begin(), v.end(), other.begin(), 0.0)) <= maxCosine)
                return true;
        rays.push_back(v);
    }
    return false;
}

namespace
{
using Correspondences = std::vector<SimilarityCorrespondence>;

Problem restrictTo(const Problem& input, const std::vector<TrackInput>& tracks,
                   const std::unordered_set<EntityId>& remaining)
{
    Problem subset;
    for (const auto& image : input.images)
        if (remaining.contains(image.id))
            subset.images.push_back(image);
    for (const auto& track : tracks)
    {
        TrackInput trimmed{track.id, {}};
        for (const auto& o : track.observations)
            if (remaining.contains(o.imageId))
                trimmed.observations.push_back(o);
        if (trimmed.observations.size() >= 2)
            subset.tracks.push_back(std::move(trimmed));
    }
    return subset;
}

bool projects(const Model& model, EntityId id, const Vec& xyz,
              const Observations& observations, double tolerance)
{
    const auto& point = model.points.at(id);
    auto ground = point.position;
    ground.position = xyz;
    for (const auto oid : point.observationIds)
    {
        const auto& o = *observations.at(oid);
        const auto hit = model.cameras.at(o.imageId).model->groundToImage(ground);
        if (!hit || !hit.value().positiveDepth ||
            !(std::hypot(hit.value().image.sample - o.pixel.sample,
                         hit.value().image.line - o.pixel.line) <= tolerance))
            return false;
    }
    return true;
}

Vec inverse(const SimilarityTransform& transform, const Vec& x)
{
    Vec y{};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            y[i] += transform.rotation[j * 3 + i] * (x[j] - transform.translation[j]) / transform.scale;
    return y;
}

// Keep each sensor coherent across a join. Its first accepted model supplies
// the lens for the joint pose/point adjustment, with all lock checks retained.
bool shareLens(CameraResult& camera, const CameraResult& reference)
{
    const auto& before = dynamic_cast<const Frame&>(*camera.model);
    const auto& donor = dynamic_cast<const Frame&>(*reference.model);
    auto state = placamera::FramePinholeNumericState::fromModel(before);
    const auto shared = placamera::FramePinholeNumericState::fromModel(donor);
    camera.effectiveIntrinsicMask = reference.effectiveIntrinsicMask;
    if (bundle::detail::compatibleSensors(state, shared))
        return true;
    if (!bundle::detail::hasParameters(camera.effectiveIntrinsicMask))
        return false;
    bundle::detail::copyCalibration(state, shared);
    const auto model = state.toModel(state.instanceId(), state.definitionId());
    if (!model || !bundle::detail::compatibleSensors(state, shared))
        return false;
    camera.model = model.value();
    return true;
}

const char* adjust(Model& joined, const Observations& observations, const Problem& input,
                   const Options& options, const Callbacks& callbacks)
{
    std::vector<ImageInput> images;
    for (const auto& image : input.images)
        if (const auto it = joined.cameras.find(image.id); it != joined.cameras.end())
        {
            images.push_back(image);
            images.back().camera = it->second.model;
        }

    bundle::FrameBundleOptions config;
    config.maxIterations = options.bundleMaxIterations;
    config.threadCount = static_cast<int>(std::clamp<std::size_t>(options.threadCount, 1, std::numeric_limits<int>::max()));
    config.refineScaleCameraPose = true;
    config.callbacks = callbacks;
    config.intrinsicMask = plabundle::IntrinsicParameterMask{};
    std::vector<TrackInput> active;
    for (const auto& [id, p] : joined.points)
    {
        config.pointSeeds.push_back({id, p.position.position});
        auto& track = active.emplace_back();
        track.id = id;
        for (auto oid : p.observationIds)
            track.observations.push_back(*observations.at(oid));
    }
    const auto solved = bundle::solveFrameBundle(images, active, config);
    if (!solved.succeeded() || solved.cameras.size() != images.size())
        return "joint_bundle_rejected";
    std::vector<CameraResult> cameras;
    for (std::size_t i = 0; i < images.size(); ++i)
    {
        const auto& state = solved.cameras[i];
        auto model = state.toModel(state.instanceId(), state.definitionId());
        if (!model)
            return "invalid_merged_camera";
        auto& c = joined.cameras.at(images[i].id);
        c.model = model.value();
        c.pose = state.pose();
        cameras.push_back(c);
    }
    auto q = plasfm::detail::measureQuality(input, cameras, solved.points, options.quality);
    if (!q.accepted)
        return "joint_quality_rejected";
    joined.points.clear();
    for (const auto& p : solved.points)
        joined.points.emplace(p.id, p);
    return nullptr;
}

// Prefer shared 3D landmarks. If the local structures are disjoint, require
// independent resection evidence in both directions and held-out checks.
bool merge(Model& target, const Model& source, const std::vector<TrackInput>& tracks,
           const Observations& observations, const Problem& input, const Options& options,
           const Callbacks& callbacks, ComponentMerge& report)
{
    plasfm::detail::WorkTimer timer(&AttemptWork::componentMerges, tracks.size());
    report.targetId = target.id;
    report.sourceId = source.id;
    for (const auto& track : tracks)
    {
        bool a = false, b = false;
        for (const auto& obs : track.observations)
        {
            a |= target.cameras.contains(obs.imageId);
            b |= source.cameras.contains(obs.imageId);
        }
        report.sharedTracks += a && b;
    }
    const auto reject = [&](const char* reason) {
        report.reason = reason;
        return false;
    };
    if (!report.sharedTracks)
        return reject("disconnected");

    const auto& policy = options.quality;
    const double maxCosine = std::cos(std::max(1.0, policy.minimumMedianParallaxDegrees) *
                                      std::numbers::pi / 180.0);
    Correspondences landmarks;
    std::set<Vec> usedSource, usedTarget;
    using Pixel = std::tuple<EntityId, double, double>;
    std::set<Pixel> usedPixels;
    const auto key = [&](EntityId id) {
        const auto& o = *observations.at(id);
        return Pixel{o.imageId, o.pixel.sample, o.pixel.line};
    };
    const auto repeated = [&](const PointResult& p) {
        return std::any_of(p.observationIds.begin(), p.observationIds.end(),
            [&](EntityId id) { return usedPixels.contains(key(id)); });
    };
    for (const auto& [id, p] : source.points)
    {
        const auto found = target.points.find(id);
        if (found == target.points.end() || usedSource.contains(p.position.position) ||
            usedTarget.contains(found->second.position.position) || repeated(p) || repeated(found->second))
            continue;
        if (reliableDepth(source, p, observations, maxCosine) &&
            reliableDepth(target, found->second, observations, maxCosine))
        {
            landmarks.push_back({id, p.position.position, found->second.position.position});
            usedSource.insert(p.position.position);
            usedTarget.insert(found->second.position.position);
            for (auto oid : p.observationIds) usedPixels.insert(key(oid));
            for (auto oid : found->second.observationIds) usedPixels.insert(key(oid));
        }
    }
    report.reliablePairs = landmarks.size();
    std::optional<CrossResection> cross;
    SimilarityTransform transform;
    std::unordered_set<EntityId> inliers;
    if (landmarks.size() < 4)
    {
        report.reason = "insufficient_independent_depth";
        cross = crossResection(target, source, tracks, observations, policy, callbacks, report);
        if (!cross) return false;
        transform = cross->transform;
    }
    else
    {
        auto consensus = [&](const SimilarityTransform& transform) {
            Correspondences accepted;
            for (const auto& m : landmarks)
            {
                if (projects(target, m.id, transform.apply(m.source), observations, policy.inlierThresholdPixels) &&
                    projects(source, m.id, inverse(transform, m.target), observations, policy.inlierThresholdPixels))
                    accepted.push_back(m);
            }
            return accepted;
        };
        Correspondences best;
        const auto consider = [&](const Correspondences& sample) {
            const auto fit = fitSimilarity(sample);
            if (!fit.succeeded)
                return;
            auto support = consensus(fit.transform);
            if (support.size() > best.size())
                best = std::move(support);
        };
        consider(landmarks);
        geometry::detail::SampleSequence samples(options.randomSeed);
        for (int i = 0; i < 128 && best.size() < landmarks.size(); ++i)
        {
            if (callbacks.cancelled())
                return reject("cancelled");
            const auto [a,b,c] = samples.draw<3>(landmarks.size());
            consider({landmarks[a], landmarks[b], landmarks[c]});
        }
        report.inliers = best.size();
        if (best.size() < 4 || 2 * best.size() <= landmarks.size())
            return reject("insufficient_cross_projection_support");
        const auto fit = fitSimilarity(best, 4);
        if (!fit.succeeded || fit.shapeRatio < 1e-6)
            return reject("degenerate_similarity");
        const auto refined = consensus(fit.transform);
        report.inliers = refined.size();
        if (refined.size() < 4 || 2 * refined.size() <= landmarks.size())
            return reject("inconsistent_similarity");
        transform = fit.transform;
        for (const auto& p : refined)
            inliers.insert(p.id);
    }

    // Leave both inputs intact until the joint adjustment and independent
    // projection checks pass. Never reintroduce a rejected shared track.
    Model joined = target;
    std::unordered_map<EntityId, EntityId> sensor;
    std::unordered_map<EntityId, const CameraResult*> lenses;
    for (const auto& image : input.images)
    {
        sensor.emplace(image.id, image.calibrationGroupId);
        if (const auto c = target.cameras.find(image.id); c != target.cameras.end())
            lenses.emplace(image.calibrationGroupId, &c->second);
    }
    for (const auto& [id, camera] : source.cameras)
    {
        auto c = camera;
        const auto& frame = dynamic_cast<const Frame&>(*c.model);
        c.pose = transform.applyPose(*c.pose, frame.groundFrame());
        c.model = std::make_shared<const Frame>(frame.withPose(frame.instanceId(), *c.pose));
        joined.cameras.emplace(id, std::move(c));
    }
    for (const auto& [id, point] : source.points)
    {
        if (inliers.contains(id))
        {
            auto& ids = joined.points.at(id).observationIds;
            ids.insert(ids.end(), point.observationIds.begin(), point.observationIds.end());
        }
        else if (!joined.points.contains(id))
        {
            auto transformed = point;
            transformed.position.position = transform.apply(point.position.position);
            joined.points.emplace(id, std::move(transformed));
        }
    }
    if (cross)
    {
        if (!verifyCrossResection(joined, *cross, policy, report, callbacks))
            return reject("cross_holdout_failed");
        for (const auto* set : {&cross->forward, &cross->reverse})
            for (const auto* o : *set)
                joined.points.at(o->trackId).observationIds.push_back(o->id);
    }
    for (const auto& [id, camera] : source.cameras)
    {
        const auto lens = lenses.find(sensor.at(id));
        if (lens != lenses.end() && !shareLens(joined.cameras.at(id), *lens->second))
            return reject("inconsistent_calibration");
    }
    if (const auto* why = adjust(joined, observations, input, options, callbacks))
        return reject(why);
    if (cross)
    {
        const auto retained = [&](const auto& links, const Model& owner) {
            std::size_t count = 0;
            for (const auto* o : links)
            {
                const auto it = joined.points.find(o->trackId);
                if (it == joined.points.end()) continue;
                const auto& p = it->second;
                if (std::find(p.observationIds.begin(), p.observationIds.end(), o->id) != p.observationIds.end() &&
                    reliableDepth(joined, p, observations, maxCosine, &owner) &&
                    projects(joined, p.id, p.position.position, observations, policy.inlierThresholdPixels))
                    ++count;
            }
            return count;
        };
        report.forwardInliers = retained(cross->forward, source);
        report.reverseInliers = retained(cross->reverse, target);
        report.inliers = report.forwardInliers + report.reverseInliers;
        if (!cross->supported(report.forwardInliers, report.reverseInliers) ||
            !verifyCrossResection(joined, *cross, policy, report, callbacks))
            return reject("cross_bridge_lost_after_bundle");
    }
    else
    {
        std::size_t retained = 0;
        for (auto id : inliers)
        {
            const auto p = joined.points.find(id);
            if (p != joined.points.end() && p->second.observationIds.size() >= 4 &&
                reliableDepth(joined, p->second, observations, maxCosine, &target) &&
                reliableDepth(joined, p->second, observations, maxCosine, &source) &&
                projects(joined, id, p->second.position.position, observations, policy.inlierThresholdPixels))
                ++retained;
        }
        if (retained < 4 || 2 * retained <= landmarks.size())
            return reject("bridge_lost_after_bundle");
        report.inliers = retained;
    }
    target = std::move(joined);
    report.accepted = true;
    report.reason = cross ? "verified_cross_resection" : "verified_similarity";
    return true;
}
// A single image can be short of support in every local block and still
// see enough independent landmarks after a verified join. Keep the accepted
// structure fixed and only refine the new pose and its observation membership.
void recoverRemaining(Model& model, const Problem& input, const std::vector<TrackInput>& tracks,
                      std::unordered_set<EntityId>& remaining, Result& result,
                      const Options& options, const Callbacks& callbacks)
{
    using Match = registration::ResectionObservation;
    std::unordered_map<EntityId, std::vector<Match>> matches;
    std::unordered_map<EntityId, std::unordered_map<EntityId, EntityId>> members;
    for (const auto& track : tracks)
    {
        const auto p = model.points.find(track.id);
        if (p == model.points.end())
            continue;
        for (const auto& o : track.observations)
            if (remaining.contains(o.imageId))
            {
                matches[o.imageId].push_back({track.id, p->second.position, o.pixel});
                members[o.imageId].emplace(track.id, o.id);
            }
    }
    std::map<EntityId, const CameraResult*> lenses;
    for (const auto& image : input.images)
        if (model.cameras.contains(image.id))
            lenses.emplace(image.calibrationGroupId, &model.cameras.at(image.id));
    std::size_t completed = 0;
    const auto total = remaining.size();
    for (auto image : input.images)
    {
        if (!remaining.contains(image.id))
            continue;
        if (!callbacks.report(Stage::Registration, WorkUnit::Resections, completed++, total))
            return;
        CameraResult camera{image.id, image.camera, {}, false};
        const auto lens = lenses.find(image.calibrationGroupId);
        if (lens != lenses.end() && !shareLens(camera, *lens->second))
            continue;
        image.camera = camera.model;
        const auto& obs = matches[image.id];
        registration::ResectionOptions config;
        config.callbacks = callbacks;
        config.maximumReprojectionErrorPixels = options.quality.inlierThresholdPixels;
        config.minimumCorrespondences = std::max<std::size_t>(obs.size() == 5 ? 5 : 6,
                                                             options.quality.minimumInliersPerCamera);
        const auto estimate = registration::estimateFramePose(image, obs, config);
        if (callbacks.cancelled())
            return;
        if (!estimate.succeeded())
        {
            result.registrationFailures.push_back(registration::detail::evidence(
                image, obs, config.minimumCorrespondences, &estimate));
            continue;
        }
        camera.pose = estimate.pose;
        camera.registered = true;
        const auto& frame = dynamic_cast<const Frame&>(*camera.model);
        camera.model = std::make_shared<const Frame>(frame.withPose(frame.instanceId(), *camera.pose));
        std::vector<PointResult> points;
        for (auto id : estimate.acceptedTrackIds)
        {
            auto point = model.points.at(id);
            point.observationIds.push_back(members.at(image.id).at(id));
            points.push_back(std::move(point));
        }
        std::vector<CameraResult> cameras{camera};
        for (const auto& [id, c] : model.cameras) cameras.push_back(c);
        // Check the whole model, including every old observation, before commit.
        const std::unordered_set<EntityId> active(estimate.acceptedTrackIds.begin(), estimate.acceptedTrackIds.end());
        for (const auto& [id, p] : model.points)
            if (!active.contains(id)) points.push_back(p);
        const auto quality = plasfm::detail::measureQuality(input, cameras, points, options.quality);
        if (!quality.accepted)
        {
            auto f = registration::detail::evidence(image, obs, config.minimumCorrespondences, &estimate);
            f.stage = RegistrationStage::Quality;
            f.reason = "post_merge_quality_rejected";
            result.registrationFailures.push_back(std::move(f));
            continue;
        }
        for (auto id : estimate.acceptedTrackIds)
            model.points.at(id).observationIds.push_back(members.at(image.id).at(id));
        model.cameras.emplace(image.id, std::move(camera));
        remaining.erase(image.id);
        result.diagnostics.push_back({DiagnosticSeverity::Info, "registered_after_merge",
            "image_id=" + std::to_string(image.id) + " inliers=" + std::to_string(estimate.acceptedTrackIds.size())});
    }
    callbacks.report(Stage::Registration, WorkUnit::Resections, completed, total);
}
} // namespace

Result recover(const Problem& input, const std::vector<TrackInput>& tracks,
               const Options& options, const Callbacks& callbacks, Result primary)
{
    if (primary.status != Status::PartialSuccess || !primary.quality.accepted ||
        primary.components.size() != 1 || primary.quality.registeredCameras < 2 ||
        primary.quality.registeredCameras + 2 > input.images.size() ||
        !input.constraints.empty() || !input.componentTies.empty())
        return primary;
    Options localOptions = options;
    localOptions.poseMode = PoseMode::Unposed;
    localOptions.initializeFromTracks = true;
    localOptions.recoverComponents = false;
    std::unordered_set<EntityId> remaining;
    for (const auto& c : primary.cameras)
        if (!c.registered)
            remaining.insert(c.imageId);

    std::vector<Model> models;
    models.emplace_back(primary);
    const auto primaryAttempts = primary.attempts.size();
    const auto assignComponent = [](AttemptReport& attempt, EntityId id) {
        attempt.componentId = id;
        for (auto& group : attempt.calibrationGroups)
            group.componentId = id;
    };
    const auto cancel = [&] {
        primary.status = Status::Cancelled;
        return std::move(primary);
    };
    while (remaining.size() >= 2)
    {
        if (callbacks.cancelled())
            return cancel();
        auto subset = restrictTo(input, tracks, remaining);
        if (subset.tracks.empty())
            break;
        const auto local = run(subset, bundle::detail::optionsForSubset(localOptions, subset), callbacks);
        if (local.status == Status::Cancelled || callbacks.cancelled())
            return cancel();
        const bool usable = (local.succeeded() || local.status == Status::PartialSuccess) &&
                            local.quality.accepted && local.quality.registeredCameras >= 2;
        if (usable)
            models.emplace_back(local);
        for (auto attempt : local.attempts)
        {
            if (usable)
                assignComponent(attempt, models.back().id);
            else
                attempt.selected = false;
            primary.attempts.push_back(std::move(attempt));
        }
        if (!usable)
        {
            primary.diagnostics.push_back({DiagnosticSeverity::Warning, "component_recovery_stopped",
                "no further local model passed initialization and quality checks"});
            break;
        }
        for (const auto& [id, camera] : models.back().cameras)
            remaining.erase(id);
        for (const auto& failure : local.registrationFailures)
            primary.registrationFailures.push_back(failure);
        primary.assembledTrackIds.insert(primary.assembledTrackIds.end(),
            local.assembledTrackIds.begin(), local.assembledTrackIds.end());
    }
    if (models.size() == 1)
        return primary;
    for (std::size_t i = 0; i < primaryAttempts; ++i)
        assignComponent(primary.attempts[i], models.front().id);
    std::unordered_set<EntityId> assembled;
    std::erase_if(primary.assembledTrackIds, [&](EntityId id) { return !assembled.insert(id).second; });
    // Local BA histories are preserved in their own attempts. They do not
    // describe a globally assembled result or a joint adjustment.
    primary.structureHistory.clear();
    primary.rejectedStructureStage.reset();
    primary.bundleRejections.clear();
    plasfm::detail::AttemptTimer timer;
    Observations observations;
    for (const auto& t : tracks)
        for (const auto& obs : t.observations)
            observations.emplace(obs.id, &obs);
    // Revisit changed pairs, including a previous target when two later
    // blocks join. Unchanged pairs are scored only once.
    std::set<std::tuple<EntityId, std::size_t, EntityId, std::size_t>> tested;
    const auto startingCount = models.size();
    for (;;)
    {
        bool changed = false;
        for (std::size_t i = 0; i < models.size() && !changed; ++i)
        {
            for (std::size_t j = i + 1; j < models.size(); ++j)
            {
                const auto& a = models[i];
                const auto& b = models[j];
                if (!tested.emplace(a.id, a.cameras.size(), b.id, b.cameras.size()).second)
                    continue;
                if (callbacks.onProgress)
                    callbacks.onProgress(Stage::ComponentMerge,
                        static_cast<double>(startingCount - models.size()) / (startingCount - 1));
                if (callbacks.cancelled())
                    return cancel();
                auto& link = primary.componentMerges.emplace_back();
                changed = merge(models[i], models[j], tracks, observations, input, options, callbacks, link);
                if (callbacks.cancelled())
                    return cancel();
                primary.diagnostics.push_back({link.accepted ? DiagnosticSeverity::Info : DiagnosticSeverity::Warning,
                    link.accepted ? "component_merged" : "component_merge_pending",
                    "source=" + std::to_string(link.sourceId) + " target=" + std::to_string(link.targetId) +
                    " shared=" + std::to_string(link.sharedTracks) + " reliable=" + std::to_string(link.reliablePairs) +
                    " inliers=" + std::to_string(link.inliers) + " forward=" + std::to_string(link.forwardInliers) +
                    " reverse=" + std::to_string(link.reverseInliers) + " holdout=" + std::to_string(link.holdoutInliers) +
                    "/" + std::to_string(link.holdoutTracks) + " reason=" + link.reason});
                if (changed)
                {
                    models.erase(models.begin() + j);
                    break;
                }
            }
        }
        if (!changed)
            break;
    }
    if (models.size() == 1 && !remaining.empty())
        recoverRemaining(models.front(), input, tracks, remaining, primary, options, callbacks);
    if (callbacks.cancelled())
        return cancel();
    std::erase_if(primary.diagnostics, [](const auto& d) {
        return d.code == "unregistered_image" || d.code == "incremental_registration_incomplete" ||
               d.code == "weak_parallax";
    });
    std::map<EntityId, CameraResult*> cameras;
    for (auto& c : primary.cameras)
        cameras.emplace(c.imageId, &c);
    primary.effectiveIntrinsicMask = {};
    primary.points.clear();
    primary.components.clear();
    for (auto& model : models)
    {
        auto& component = primary.components.emplace_back();
        component.id = model.id;
        for (auto& [id, c] : model.cameras)
        {
            for (std::size_t i = 0; i < c.effectiveIntrinsicMask.size(); ++i)
                primary.effectiveIntrinsicMask[i] |= c.effectiveIntrinsicMask[i];
            c.componentId = model.id;
            component.imageIds.push_back(id);
            *cameras.at(id) = std::move(c);
        }
        for (auto& [id, p] : model.points)
        {
            p.componentId = model.id;
            component.pointIds.push_back(id);
            primary.points.push_back(std::move(p));
        }
    }
    primary.status = remaining.empty() && models.size() == 1 ? Status::Success : Status::PartialSuccess;
    if (callbacks.onProgress)
        callbacks.onProgress(Stage::ComponentMerge, 1.0);
    if (callbacks.cancelled())
        return cancel();
    plasfm::detail::assess(input, primary, options, AttemptMethod::Components);
    timer.finish(primary);
    return primary;
}
} // namespace plasfm::components::detail
