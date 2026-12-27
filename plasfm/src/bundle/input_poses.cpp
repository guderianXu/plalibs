#include "input_poses.hpp"
#include "policy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <unordered_map>
#include <unordered_set>

namespace plasfm::bundle::detail
{
namespace
{
Result invalid(const char* message)
{
    Result result;
    result.status = Status::InvalidInput;
    result.diagnostics.push_back({DiagnosticSeverity::Error, "invalid_pose_constraints", message});
    return result;
}
} // namespace

Result adjustInputPoses(const Problem& problem, const std::vector<TrackInput>& tracks,
                        const Options& options, const Callbacks& callbacks)
{
    const auto& constraints = problem.constraints;
    FrameBundleOptions settings;
    settings.automaticGauge = true;
    settings.callbacks = callbacks;
    settings.refineCameraPose = options.poseMode == PoseMode::RefineInput && options.refineCameraPose;
    settings.enablePointFilter = options.enableBundlePointFilter;
    settings.maxIterations = options.bundleMaxIterations;
    settings.threadCount = static_cast<int>(std::clamp<std::size_t>(
        options.threadCount, 1, std::numeric_limits<int>::max()));
    configureCalibration(settings, options);
    settings.fixedCameraIds = constraints.fixedCameraIds;
    settings.posePriors = constraints.posePriors;
    settings.pointConstraints = constraints.pointConstraints;
    settings.scaleBars = constraints.scaleBars;
    settings.pointSeeds = constraints.fixedPoints;
    std::unordered_set<EntityId> fixed(settings.fixedCameraIds.begin(), settings.fixedCameraIds.end());
    if (fixed.size() != settings.fixedCameraIds.size())
        return invalid("duplicate fixed image ID");
    for (const auto& p : settings.posePriors)
        if (!settings.refineCameraPose || fixed.contains(p.imageId))
            return invalid("a fixed pose cannot also have a weighted prior");
    std::unordered_set<EntityId> fixedTracks;
    for (const auto& p : constraints.fixedPoints)
    {
        if (!p.trackId || !fixedTracks.insert(p.trackId).second ||
            !std::all_of(p.point.begin(), p.point.end(), [](double x) { return std::isfinite(x); }))
            return invalid("fixed points need a unique track ID and finite coordinates");
        settings.fixedTrackIds.push_back(p.trackId);
    }
    std::unordered_set<EntityId> seeds, available;
    for (const auto& track : tracks)
        available.insert(track.id);
    for (const auto& seed : problem.pointSeeds)
    {
        if (!available.contains(seed.trackId) || !seeds.insert(seed.trackId).second ||
            !std::all_of(seed.point.begin(), seed.point.end(), [](double x) { return std::isfinite(x); }))
            return invalid("structure seeds require known unique tracks and finite coordinates");
        if (!fixedTracks.contains(seed.trackId))
            settings.pointSeeds.push_back(seed);
    }
    if (!problem.componentTies.empty())
        return invalid("component ties require independent component reconstruction");
    if (callbacks.onProgress)
        callbacks.onProgress(Stage::BundleAdjustment, 0.0);
    Result result;
    if (callbacks.cancelled())
    {
        result.status = Status::Cancelled;
        return result;
    }
    auto solved = solveFrameBundle(problem.images, tracks, settings);
    result.diagnostics = std::move(solved.diagnostics);
    result.status = solved.status;
    if (solved.rejection)
        result.bundleRejections.push_back(*solved.rejection);
    if (!solved.succeeded())
        return result;
    if (solved.cameras.size() != problem.images.size() || solved.points.empty())
    {
        result.status = Status::Failed;
        return result;
    }
    result.effectiveIntrinsicMask = solved.committedCalibrationMask;
    result.points = std::move(solved.points);
    std::unordered_set<EntityId> active;
    for (const auto& p : result.points)
        active.insert(p.id);
    std::unordered_set<EntityId> supported;
    for (const auto& t : tracks)
        if (active.contains(t.id))
            for (const auto& obs : t.observations)
                supported.insert(obs.imageId);
    for (std::size_t i = 0; i < problem.images.size(); ++i)
    {
        const auto& image = problem.images[i];
        const auto& state = solved.cameras[i];
        const auto& before = dynamic_cast<const placamera::FramePinholeModel&>(*image.camera).pose();
        if ((!settings.refineCameraPose || fixed.contains(image.id)) &&
            (before.center != state.pose().center || before.cameraToWorldRotation != state.pose().cameraToWorldRotation))
            return invalid("fixed camera moved during adjustment");
        auto model = state.toModel(state.instanceId(), state.definitionId());
        if (!model)
            return invalid("could not materialize adjusted camera");
        const bool registered = supported.contains(image.id);
        result.cameras.push_back({image.id, model.value(), state.pose(), registered});
        if (!registered)
        {
            result.status = Status::PartialSuccess;
            result.diagnostics.push_back({DiagnosticSeverity::Warning, "pose_without_support",
                "input image " + std::to_string(image.id) + " has no surviving projections"});
        }
    }
    if (callbacks.onProgress)
        callbacks.onProgress(Stage::BundleAdjustment, 1.0);
    if (callbacks.cancelled())
        result.status = Status::Cancelled;
    return result;
}

void resolveScale(Result& result, const std::vector<ScaleBar>& bars)
{
    if (bars.empty() || (!result.succeeded() && result.status != Status::PartialSuccess))
        return;
    std::unordered_map<EntityId, placamera::Vector3> points;
    for (const auto& point : result.points)
        points.emplace(point.id, point.position.position);
    double numerator = 0, denominator = 0;
    for (const auto& bar : bars)
    {
        if (!points.contains(bar.firstTrackId) || !points.contains(bar.secondTrackId))
        {
            result.status = Status::Failed;
            result.diagnostics.push_back({DiagnosticSeverity::Error, "scale_bar_unavailable",
                                          "both scale bar tracks must survive triangulation and filtering"});
            return;
        }
        const auto& a = points.at(bar.firstTrackId);
        const auto& b = points.at(bar.secondTrackId);
        const double length = std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
        const double weight = bar.weight / (bar.sigmaMeters * bar.sigmaMeters);
        numerator += weight * length * bar.distanceMeters;
        denominator += weight * length * length;
    }
    const double scale = denominator > 0 ? numerator / denominator : 0;
    if (!std::isfinite(scale) || scale <= 0)
    {
        result.status = Status::Failed;
        result.diagnostics.push_back({DiagnosticSeverity::Error, "degenerate_scale_bars",
                                      "no finite scale could be recovered from scale bars"});
        return;
    }
    for (auto& point : result.points)
        for (double& x : point.position.position)
            x *= scale;
    for (auto& camera : result.cameras)
    {
        if (!camera.registered || !camera.pose)
            continue;
        for (double& x : camera.pose->center)
            x *= scale;
        const auto& frame = dynamic_cast<const placamera::FramePinholeModel&>(*camera.model);
        camera.model = std::make_shared<const placamera::FramePinholeModel>(
            frame.withPose(frame.instanceId(), *camera.pose));
    }
    result.diagnostics.push_back({DiagnosticSeverity::Info, "metric_scale_resolved",
                                  "weighted scale from point distances: " + std::to_string(scale)});
}
} // namespace plasfm::bundle::detail
