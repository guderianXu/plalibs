#include "frame_tracks.hpp"
#include "p3p.hpp"
#include "evidence.hpp"
#include "plasfm/initialization/initial_pair_trial.hpp"

#include "../bundle/frame_refinement.hpp"
#include "../bundle/policy.hpp"
#include "../quality.hpp"
#include "../work.hpp"
#include "../initialization/track_pair.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace plasfm::registration::detail
{
namespace
{
using Frame = placamera::FramePinholeModel;
using Numeric = placamera::FramePinholeNumericState;
using Images = std::vector<ImageInput>;
using Tracks = std::vector<TrackInput>;
using Mask = plabundle::IntrinsicParameterMask;
using Parameter = plabundle::IntrinsicParameter;
using Pair = std::array<EntityId, 2>;
using Quality = bundle::detail::TrialQuality;

const Frame& frame(const ImageInput& image)
{
    return dynamic_cast<const Frame&>(*image.camera);
}

void setPose(ImageInput& image, const placamera::Pose& pose)
{
    const auto& model = frame(image);
    image.camera = std::make_shared<const Frame>(model.withPose(model.instanceId(), pose));
}

void info(Result& result, const char* code, std::string message)
{
    result.diagnostics.push_back({DiagnosticSeverity::Info, code, std::move(message)});
}

Mask previousMask(bool trial, bool unknownFocal)
{
    Mask mask{};
    mask[static_cast<std::size_t>(Parameter::RadialK1)] = true;
    if (trial || unknownFocal)
        mask[static_cast<std::size_t>(Parameter::FocalLength)] = true;
    if (trial)
        mask[static_cast<std::size_t>(Parameter::RadialK2)] = true;
    return mask;
}

// Track IDs remain stable while each active block sees only the registered
// observations. Missing tracks are reconsidered whenever geometry improves.
struct Block
{
    std::map<EntityId, ImageInput> all;
    std::set<EntityId> registered;
    Mask mask;
    const Callbacks& callbacks;
    Tracks visible;
    std::vector<PointResult> points;

    std::vector<CameraResult> cameras(const Problem& problem) const
    {
        std::vector<CameraResult> out;
        for (const auto& image : problem.images)
        {
            const auto& current = all.at(image.id);
            const bool active = registered.contains(image.id);
            out.push_back({image.id, current.camera,
                active ? std::optional{frame(current).pose()} : std::nullopt, active});
        }
        return out;
    }

    Images images() const
    {
        Images result;
        for (const auto id : registered)
            result.push_back(all.at(id));
        return result;
    }

    void updateVisible(const Tracks& raw)
    {
        visible.clear();
        for (const auto& input : raw)
        {
            TrackInput track{input.id, {}};
            for (const auto& obs : input.observations)
                if (registered.contains(obs.imageId))
                    track.observations.push_back(obs);
            if (track.observations.size() >= 2)
                visible.push_back(std::move(track));
        }
        points = bundle::detail::growStructure(images(), visible, points);
    }

    bundle::FrameBundleOptions settings(const Options& options) const
    {
        bundle::FrameBundleOptions result;
        // Rebind the gauge to the first and last active views when the
        // block grows. Only the distance to the second anchor stays fixed.
        result.anchorCameraIndex = 0;
        result.scaleCameraIndex = registered.size() - 1;
        result.maxIterations = options.bundleMaxIterations;
        result.threadCount = static_cast<int>(std::clamp<std::size_t>(
            options.threadCount, 1, std::numeric_limits<int>::max()));
        result.refineScaleCameraPose = true;
        bundle::detail::configureCalibration(result, options, mask);
        result.callbacks = callbacks;
        for (const auto& point : points)
            result.pointSeeds.push_back({point.id, point.position.position});
        return result;
    }

    Tracks active(Tracks* deferred = nullptr) const
    {
        std::unordered_set<EntityId> ids;
        for (const auto& point : points)
            ids.insert(point.id);
        Tracks selected;
        for (const auto& track : visible)
        {
            if (ids.contains(track.id))
                selected.push_back(track);
            else if (deferred)
                deferred->push_back(track);
        }
        return selected;
    }

    bool apply(bundle::FrameBundleResult& solved)
    {
        if (!solved.succeeded() || solved.cameras.size() != registered.size() || solved.points.empty())
            return false;
        std::size_t i = 0;
        for (auto& [id, image] : all)
        {
            auto state = Numeric::fromModel(frame(image));
            if (registered.contains(id))
                state = solved.cameras[i++];
            else
            {
                const auto* shared = bundle::detail::calibrationSource(solved, image.calibrationGroupId);
                if (!shared)
                    continue;
                bundle::detail::copyCalibration(state, *shared);
            }
            auto model = state.toModel(state.instanceId(), state.definitionId());
            if (!model)
                return false;
            image.camera = model.value();
        }
        mask = solved.committedCalibrationMask;
        points = std::move(solved.points);
        return true;
    }

    bool optimize(const Options& options, bool trial, Quality* score = nullptr, Result* output = nullptr)
    {
        plasfm::detail::BundlePhase phase(trial ? &AttemptWork::trialBundle : &AttemptWork::growthBundle);
        for (int pass = 0; pass < 5; ++pass)
        {
            auto config = settings(options);
            config.maxIterations = std::min(config.maxIterations, trial ? 20 : 10);
            const auto before = points.size();
            auto solved = bundle::detail::adjustFrames(images(), active(), config,
                                                       bundle::detail::CalibrationStage::Growth);
            if (!apply(solved))
            {
                if (output)
                {
                    if (solved.rejection)
                        output->bundleRejections.push_back(*solved.rejection);
                    output->diagnostics.insert(output->diagnostics.end(),
                                               solved.diagnostics.begin(), solved.diagnostics.end());
                }
                return false;
            }
            if (output)
                info(*output, "track_growth_adjusted",
                     "points=" + std::to_string(before) + " cost=" + std::to_string(solved.initialCost) +
                     " -> " + std::to_string(solved.finalCost));
            points = bundle::detail::growStructure(images(), visible, points, score);
            if (points.size() < before + (trial ? 100 : 1))
                break;
        }
        return !points.empty();
    }

    bool refine(const Options& options, Result& result, bool releaseSensor = false)
    {
        plasfm::detail::BundlePhase phase(result.structureHistory.empty()
            ? &AttemptWork::localBundle : &AttemptWork::finalBundle);
        Tracks deferred;
        const auto selected = active(&deferred);
        auto config = settings(options);
        // Only the assembled block may try unrestricted shared calibration.
        // Keep the inputs intact so a rejected solve cannot contaminate a retry.
        if (releaseSensor && config.adaptiveCalibrationMask && options.intrinsicPolicy == IntrinsicPolicy::Automatic)
            for (const auto field : {Parameter::FocalLength, Parameter::PrincipalPointX, Parameter::PrincipalPointY,
                                     Parameter::RadialK1, Parameter::RadialK2, Parameter::RadialK3,
                                     Parameter::TangentialP1, Parameter::TangentialP2})
                (*config.adaptiveCalibrationMask)[static_cast<std::size_t>(field)] = true;
        auto adjust = [&] {
            auto solution = bundle::refineFrameStructure(images(), selected, deferred, config);
            if (solution.rejection)
            {
                solution.rejection->stage = result.structureHistory.empty()
                    ? StructureStage::Local : StructureStage::Final;
                result.bundleRejections.push_back(*solution.rejection);
            }
            return solution;
        };
        auto solved = adjust();
        if (solved.status == Status::Failed && config.adaptiveCalibrationMask &&
            *config.adaptiveCalibrationMask != mask && !callbacks.cancelled())
        {
            // Near-parallel camera axes can leave focal length and depth
            // poorly constrained. Retain every BA quality check on the retry.
            const auto reason = solved.diagnostics.empty() ? std::string{} : solved.diagnostics.back().message;
            result.diagnostics.push_back({DiagnosticSeverity::Warning, "track_calibration_retry",
                "retrying final BA with adaptive calibration after full calibration failed. " + reason});
            config.adaptiveCalibrationMask = mask;
            solved = adjust();
        }
        for (const auto& diagnostic : solved.diagnostics)
            if (diagnostic.code != "frame_bundle_solved")
                result.diagnostics.push_back(diagnostic);
        return apply(solved);
    }
};

struct NextView
{
    EntityId id;
    placamera::Pose pose;
    std::size_t support;
    std::size_t total;
};

std::vector<NextView> resect(const Block& block, const Tracks& raw, std::uint64_t seed,
                             std::vector<RegistrationFailure>* failures = nullptr)
{
    std::unordered_map<EntityId, const PointResult*> landmarks;
    for (const auto& p : block.points)
        landmarks.emplace(p.id, &p);
    std::map<EntityId, std::vector<ResectionObservation>> correspondences;
    for (const auto& track : raw)
    {
        const auto p = landmarks.find(track.id);
        if (p == landmarks.end())
            continue;
        for (const auto& obs : track.observations)
            if (!block.registered.contains(obs.imageId))
                correspondences[obs.imageId].push_back({track.id, p->second->position, obs.pixel});
    }

    if (failures)
    {
        failures->clear();
        for (const auto& [id, image] : block.all)
            if (!block.registered.contains(id) && !correspondences.contains(id))
                failures->push_back(evidence(image, {}, 5));
    }
    std::vector<NextView> candidates;
    std::size_t completed = 0;
    for (const auto& [id, matches] : correspondences)
    {
        if (!block.callbacks.report(Stage::Registration, WorkUnit::Resections, completed++, correspondences.size()))
            return {};
        const auto& image = block.all.at(id);
        if (matches.size() < 5)
        {
            if (failures)
                failures->push_back(evidence(image, matches, 5));
            continue;
        }
        const auto estimate = resectTracks(image, matches, seed, block.callbacks);
        if (estimate.succeeded())
            candidates.push_back({id, *estimate.pose, estimate.acceptedTrackIds.size(), matches.size()});
        else if (failures)
            failures->push_back(evidence(image, matches, 5, &estimate));
    }
    if (!block.callbacks.report(Stage::Registration, WorkUnit::Resections, completed, correspondences.size()))
        return {};
    std::sort(candidates.begin(), candidates.end(), [](const NextView& a, const NextView& b) {
        return std::tie(a.support, a.id) > std::tie(b.support, b.id);
    });
    return candidates;
}

struct Candidate
{
    Pair ids;
    std::size_t matches;
    initialization::detail::TrackPair geometry;
};

struct Score
{
    std::size_t views;
    Quality quality;

    bool stable(std::size_t total) const
    {
        return views >= std::min<std::size_t>(3, total) && quality.points >= 100 &&
               quality.accuracy >= 0.0025 && quality.worstCameraRms <= 0.5;
    }

    auto rank(const Score& baseline) const
    {
        const int support = quality.points >= 100 ? 1 : quality.points < baseline.quality.points ? -1 : 0;
        const int accuracy = quality.accuracy >= 0.0025 ? 1 : quality.accuracy < baseline.quality.accuracy ? -1 : 0;
        return std::tuple{views, support, accuracy, -quality.worstCameraRms, quality.accuracy, quality.points};
    }
};

Block start(const std::map<EntityId, ImageInput>& images, const Tracks& raw,
            const Candidate& candidate, bool trial, const Callbacks& callbacks, bool unknownFocal = false)
{
    const auto [first, second] = candidate.ids;
    Block block{images, {first, second}, previousMask(trial, unknownFocal), callbacks, {}, {}};
    setPose(block.all.at(second), candidate.geometry.secondPose);
    block.updateVisible(raw);
    return block;
}

std::optional<Score> evaluate(const std::map<EntityId, ImageInput>& images, const Tracks& raw,
                              const Candidate& candidate, const Options& options, const Callbacks& callbacks)
{
    auto block = start(images, raw, candidate, true, callbacks);
    Quality quality;
    if (!block.optimize(options, true, &quality))
        return std::nullopt;
    if (images.size() > 2)
    {
        const auto views = resect(block, raw, options.randomSeed);
        if (views.empty())
            return Score{2, {}};
        const auto& next = views.front();
        setPose(block.all.at(next.id), next.pose);
        block.registered.insert(next.id);
        block.updateVisible(raw);
        if (!block.optimize(options, true, &quality))
            return std::nullopt;
    }
    return Score{block.registered.size(), quality};
}

// Reuse the independently scored two-view solver on *only* the observations
// already joined by each input track. Track IDs and the full block stay intact.
std::optional<initialization::detail::TrackPair> recoverTrackPair(
    const ImageInput& a, const ImageInput& b, const Tracks& common,
    const Options& options, const Callbacks& callbacks, RegistrationFailure& failure)
{
    Problem pair;
    pair.images = {a, b};
    pair.verifiedPairs.push_back({a.id, b.id, {}, 1});
    auto& inliers = pair.verifiedPairs.front().inliers;
    for (const auto& track : common)
    {
        const auto& obs = track.observations;
        pair.observations.insert(pair.observations.end(), obs.begin(), obs.end());
        inliers.push_back({track.id, obs[0].id, obs[1].id});
    }
    const initialization::InitialPairCandidate candidate{1, a.id, b.id, common.size()};
    const auto trial = initialization::evaluateInitialPairTrial(
        pair, common, candidate, options, {options.quality.robustPairThresholdPixels, callbacks});
    if (!trial.succeeded() || trial.bundle.points.size() < 8)
    {
        failure = seedFailure(trial.initialization);
        if (trial.succeeded())
        {
            failure.stage = RegistrationStage::Triangulation;
            failure.reason = "insufficient_seed_points";
        }
        return std::nullopt;
    }
    return initialization::detail::TrackPair{*trial.initialization.secondPose, trial.bundle.points.size()};
}

std::optional<Candidate> choosePair(const std::map<EntityId, ImageInput>& images, const Tracks& raw,
                                    const Options& options, const Callbacks& callbacks, Result& result,
                                    bool robustPair)
{
    plasfm::detail::BundlePhase phase(&AttemptWork::trialBundle);
    std::map<Pair, std::size_t> counts;
    for (const auto& track : raw)
    {
        if (callbacks.cancelled())
            return std::nullopt;
        for (std::size_t i = 0; i < track.observations.size(); ++i)
            for (std::size_t j = i + 1; j < track.observations.size(); ++j)
                ++counts[{track.observations[i].imageId, track.observations[j].imageId}];
    }

    std::vector<std::pair<std::size_t, Pair>> order;
    for (const auto& [ids, count] : counts)
        if (count >= 10)
            order.emplace_back(count, ids);
    std::sort(order.rbegin(), order.rend());
    // Match the existing trial budget; a failed seed must not turn a large
    // unposed job into an exhaustive collection of speculative BAs.
    if (robustPair && order.size() > 40)
        order.resize(40);
    std::map<EntityId, RegistrationFailure> lastFailures;
    auto noteSeed = [&](const Pair& ids, std::size_t count, RegistrationFailure failure) {
        failure.seedMatches = count;
        for (int i = 0; i < 2; ++i)
        {
            failure.imageId = ids[i];
            failure.seedPartnerId = ids[1 - i];
            lastFailures[ids[i]] = failure;
        }
    };
    std::vector<Candidate> candidates;
    std::size_t bestSupport = 0;
    std::size_t completed = 0;
    for (const auto& [count, ids] : order)
    {
        if (count < std::min<std::size_t>(1000, bestSupport / 2))
            break;
        if (!callbacks.report(Stage::Initialization, WorkUnit::CandidatePairs, completed++, order.size()))
        {
            result.status = Status::Cancelled;
            return std::nullopt;
        }
        std::optional<plasfm::detail::WorkTimer> timer;
        if (!robustPair)
            timer.emplace(&AttemptWork::initialPairs, count);
        Tracks common;
        for (const auto& track : raw)
        {
            const Observation* a = nullptr;
            const Observation* b = nullptr;
            for (const auto& m : track.observations)
            {
                if (m.imageId == ids[0]) a = &m;
                if (m.imageId == ids[1]) b = &m;
            }
            if (a && b)
                common.push_back({track.id, {*a, *b}});
        }
        const auto& first = images.at(ids[0]);
        const auto& second = images.at(ids[1]);
        RegistrationFailure failure;
        auto geometry = robustPair ? recoverTrackPair(first, second, common, options, callbacks, failure)
            : initialization::detail::estimateTrackPair(first, second, common, options.randomSeed,
                                                        options.refineFocalDuringRegistration, callbacks, failure);
        if (geometry)
        {
            bestSupport = std::max(bestSupport, geometry->support);
            candidates.push_back({ids, count, *geometry});
        }
        else
            noteSeed(ids, count, std::move(failure));
    }
    if (!callbacks.report(Stage::Initialization, WorkUnit::CandidatePairs, completed, order.size()))
        return std::nullopt;
    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return std::tie(a.geometry.support, a.matches, a.ids) > std::tie(b.geometry.support, b.matches, b.ids);
    });

    std::optional<Candidate> chosen;
    std::optional<Score> best, baseline;
    for (std::size_t i = 0; i < std::min<std::size_t>(40, candidates.size()); ++i)
    {
        const auto& c = candidates[i];
        if (c.geometry.support < std::min<std::size_t>(1000, bestSupport / 2))
            break;
        if (callbacks.shouldCancel && callbacks.shouldCancel())
        {
            result.status = Status::Cancelled;
            return std::nullopt;
        }
        const auto score = evaluate(images, raw, c, options, callbacks);
        if (!score)
        {
            RegistrationFailure failure;
            failure.stage = RegistrationStage::BundleAdjustment;
            failure.reason = "seed_bundle_rejected";
            failure.geometricInliers = c.geometry.support;
            noteSeed(c.ids, c.matches, std::move(failure));
            continue;
        }
        info(result, "track_pair_trial", "images " + std::to_string(c.ids[0]) + "," + std::to_string(c.ids[1]) +
             " support=" + std::to_string(c.geometry.support) + "/" + std::to_string(c.matches) +
             " views=" + std::to_string(score->views) + " points=" + std::to_string(score->quality.points) +
             " accuracy=" + std::to_string(score->quality.accuracy) +
             " worst_rms=" + std::to_string(score->quality.worstCameraRms));
        if (!baseline)
            baseline = score;
        if (!best || score->rank(*baseline) > best->rank(*baseline))
        {
            chosen = c;
            best = score;
        }
        if (best->stable(images.size()))
            break;
    }
    if (!chosen)
        for (const auto& [id, image] : images)
        {
            auto& failure = lastFailures[id];
            failure.imageId = id;
            if (failure.reason.empty())
                failure.reason = "insufficient_pair_matches";
            result.registrationFailures.push_back(std::move(failure));
        }
    return chosen;
}

std::string summary(const Block& block)
{
    std::size_t measurements = 0;
    for (const auto& point : block.points)
        measurements += point.observationIds.size();
    const auto& camera = frame(block.all.begin()->second).pinholeDefinition();
    return "views=" + std::to_string(block.registered.size()) + " points=" + std::to_string(block.points.size()) +
           " observations=" + std::to_string(measurements) + " f=" + std::to_string(camera.intrinsics().focalX) +
           " k1=" + std::to_string(camera.distortion().radialK1);
}
} // namespace

Result reconstructTracks(const Problem& problem, const Options& options, const Callbacks& callbacks,
                         bool robustPair)
{
    Result result;
    const auto cancelled = [&] {
        if (!callbacks.shouldCancel || !callbacks.shouldCancel())
            return false;
        result.status = Status::Cancelled;
        return true;
    };
    const auto fail = [&](Status status, const char* message) {
        result.status = status;
        result.diagnostics.push_back({DiagnosticSeverity::Error, "frame_tracks_failed", message});
        return result;
    };
    if (problem.images.size() < 2 || problem.tracks.empty() || !problem.componentTies.empty() ||
        !options.refineCameraPose || options.bundleMaxIterations < 1)
        return fail(Status::InvalidInput, "raw frame reconstruction needs unposed tracks and pose refinement");
    std::map<EntityId, ImageInput> images;
    std::map<EntityId, Numeric> sensors;
    for (auto image : problem.images)
    {
        const auto* model = dynamic_cast<const Frame*>(image.camera.get());
        if (!model || model->pinholeDefinition().projectionModel() != placamera::FrameProjectionModel::Perspective ||
            model->acquisition().rollingShutterMode != placamera::RollingShutterMode::Disabled ||
            !model->acquisition().rollingShutter.isIdentity() || model->pinholeDefinition().depthAxisFlipped())
            return fail(Status::UnsupportedCameraModel, "expected global-shutter perspective frames with positive depth");
        const auto state = Numeric::fromModel(*model);
        const auto [sensor, inserted] = sensors.try_emplace(image.calibrationGroupId, state);
        if ((!images.empty() && model->groundFrame() != frame(images.begin()->second).groundFrame()) ||
            (!inserted && !bundle::detail::compatibleSensors(sensor->second, state)))
            return fail(Status::InvalidInput, "raw tracks need compatible calibration per group and a common frame");
        setPose(image, placamera::Pose::create(model->groundFrame(), {0, 0, 0}, {1, 0, 0, 0, 1, 0, 0, 0, 1}));
        images.emplace(image.id, std::move(image));
    }
    Tracks raw = problem.tracks;
    std::sort(raw.begin(), raw.end(), [](const auto& a, const auto& b) { return a.id < b.id; });
    for (auto& track : raw)
    {
        auto& obs = track.observations;
        std::sort(obs.begin(), obs.end(), [](const auto& a, const auto& b) { return a.imageId < b.imageId; });
        if (obs.size() < 2 || std::adjacent_find(obs.begin(), obs.end(),
            [](const auto& a, const auto& b) { return a.imageId == b.imageId; }) != obs.end())
            return fail(Status::InvalidInput, "expected at least two distinct views and one measurement per frame");
    }

    if (callbacks.onProgress)
        callbacks.onProgress(Stage::Initialization, 0.0);
    if (cancelled())
        return result;
    const auto pair = choosePair(images, raw, options, callbacks, result, robustPair);
    if (result.status == Status::Cancelled || cancelled())
        return result;
    if (!pair)
        return fail(Status::Failed, "no initial image pair passed calibrated geometric verification");
    result.initialImageIds = pair->ids;
    auto block = start(images, raw, *pair, false, callbacks, options.refineFocalDuringRegistration);
    info(result, "track_pair_selected", "images " + std::to_string(pair->ids[0]) + "," +
         std::to_string(pair->ids[1]) + " " + summary(block));

    const auto bundleFailed = [&](const char* phase, const char* message) {
        if (cancelled())
            return result;
        for (auto id : block.registered)
        {
            RegistrationFailure failure;
            failure.imageId = id;
            failure.stage = RegistrationStage::BundleAdjustment;
            failure.reason = phase;
            result.registrationFailures.push_back(std::move(failure));
        }
        return fail(Status::Failed, message);
    };
    for (;;)
    {
        if (cancelled())
            return result;
        if (!block.optimize(options, false, nullptr, &result))
            return bundleFailed("growth_bundle_rejected", "incremental adjustment failed");
        info(result, "track_growth", summary(block));
        if (callbacks.onProgress)
            callbacks.onProgress(Stage::Registration, static_cast<double>(block.registered.size()) / images.size());
        if (!callbacks.report(Stage::Registration, WorkUnit::RegisteredImages, block.registered.size(), images.size()))
        {
            result.status = Status::Cancelled;
            return result;
        }
        if (block.registered.size() == images.size())
            break;
        const auto candidates = resect(block, raw, options.randomSeed, &result.registrationFailures);
        if (candidates.empty())
            break;
        const auto support = candidates.front().support;
        const auto minimum = support < 100 ? std::max<std::size_t>(2, 3 * support / 4)
                                           : std::min<std::size_t>(1000, support / 2 + 25);
        for (const auto& view : candidates)
        {
            if (view.support < minimum)
                break;
            setPose(block.all.at(view.id), view.pose);
            block.registered.insert(view.id);
            info(result, "track_view_registered", "image " + std::to_string(view.id) + " support=" +
                 std::to_string(view.support) + "/" + std::to_string(view.total));
        }
        block.updateVisible(raw);
    }
    if (block.registered.size() == images.size())
        result.registrationFailures.clear();
    if (callbacks.onProgress)
        callbacks.onProgress(Stage::BundleAdjustment, 0.0);
    if (cancelled())
        return result;
    if (!block.refine(options, result))
    {
        if (!result.bundleRejections.empty())
            result.rejectedStructureStage = StructureStage::Local;
        return bundleFailed("local_bundle_rejected", "local frame adjustment failed");
    }
    info(result, "track_local_refined", summary(block));

    // Reassembly may reintroduce tracks removed by local adjustment.
    std::unordered_set<EntityId> previous;
    auto snapshot = [&](StructureStage stage) {
        StructureReport report{};
        report.stage = stage;
        report.effectiveIntrinsicMask = block.mask;
        report.quality = plasfm::detail::measureQuality(problem, block.cameras(problem), block.points, options.quality);
        std::unordered_set<EntityId> current;
        for (const auto& point : block.points)
        {
            if (!previous.erase(point.id) && stage != StructureStage::Local)
                report.addedTrackIds.push_back(point.id);
            current.insert(point.id);
        }
        report.removedTrackIds.assign(previous.begin(), previous.end());
        std::sort(report.removedTrackIds.begin(), report.removedTrackIds.end());
        previous = std::move(current);
        result.structureHistory.push_back(std::move(report));
    };
    snapshot(StructureStage::Local);
    auto localImages = block.all;
    auto localPoints = std::move(block.points);
    const auto localMask = block.mask;
    block.points.clear();
    block.updateVisible(raw);
    snapshot(StructureStage::Assembled);
    for (const auto& point : block.points)
        result.assembledTrackIds.push_back(point.id);
    info(result, "track_block_assembled", summary(block));
    if (callbacks.onProgress)
        callbacks.onProgress(Stage::BundleAdjustment, 0.5);
    if (cancelled())
        return result;
    const auto checkpoint = result.diagnostics.size();
    const auto gateCheckpoint = result.bundleRejections.size();
    const bool refined = block.refine(options, result, options.refineSharedIntrinsics);
    if (cancelled())
        return result;
    if (refined)
        snapshot(StructureStage::Final);
    const auto& local = result.structureHistory.front().quality;
    const auto& assembly = result.structureHistory[1];
    const bool rejected = refined ? !result.structureHistory.back().quality.accepted :
        result.bundleRejections.size() > gateCheckpoint;
    if (rejected)
        result.rejectedStructureStage = StructureStage::Final;
    if (rejected && local.accepted)
    {
        for (auto i = checkpoint; i < result.diagnostics.size(); ++i)
            if (result.diagnostics[i].severity == DiagnosticSeverity::Error)
                result.diagnostics[i].severity = DiagnosticSeverity::Warning;
        block.points = std::move(localPoints);
        block.all = std::move(localImages);
        block.mask = localMask;
        result.structureHistory.front().selected = true;
        result.diagnostics.push_back({DiagnosticSeverity::Warning, "assembled_quality_rejected",
            "retained validated local structure, local_rms_px=" + std::to_string(local.rmsPixels) +
            " assembled_rms_px=" + std::to_string(assembly.quality.rmsPixels) +
            " added=" + std::to_string(assembly.addedTrackIds.size()) +
            " removed=" + std::to_string(assembly.removedTrackIds.size())});
    }
    else if (!refined)
        return bundleFailed("final_bundle_rejected", "assembled frame adjustment failed");
    else
    {
        result.structureHistory.back().selected = true;
        info(result, "track_final_refined", summary(block));
    }
    if (callbacks.onProgress)
        callbacks.onProgress(Stage::Publication, 1.0);

    ComponentResult component;
    component.id = 1;
    result.cameras = block.cameras(problem);
    for (const auto& camera : result.cameras)
        if (camera.registered)
            component.imageIds.push_back(camera.imageId);
    result.effectiveIntrinsicMask = block.mask;
    result.points = std::move(block.points);
    for (const auto& point : result.points)
        component.pointIds.push_back(point.id);
    result.components.push_back(std::move(component));
    result.status = block.registered.size() == images.size() ? Status::Success : Status::PartialSuccess;
    if (result.status == Status::PartialSuccess)
        info(result, "incremental_registration_incomplete", "insufficient support for the remaining frames");
    return result;
}
} // namespace plasfm::registration::detail
