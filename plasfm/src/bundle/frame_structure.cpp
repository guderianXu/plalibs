#include "plasfm/bundle/frame_bundle.hpp"
#include "plasfm/geometry/camera_geometry.hpp"
#include "frame_refinement.hpp"

#include <plamatrix/dense/matrix.h>
#include <plamatrix/dense/svd.h>

#include <algorithm>
#include "../work.hpp"
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace plasfm::bundle
{
namespace
{

using CameraIndex = std::unordered_map<EntityId, std::size_t>;
using Cameras = std::vector<placamera::FramePinholeNumericState>;
using Pair = std::pair<EntityId, EntityId>;

FrameBundleResult failure(Status status, const char* message)
{
    FrameBundleResult result;
    result.status = status;
    result.diagnostics.push_back({DiagnosticSeverity::Error, "frame_structure_failed", message});
    return result;
}

// During adaptive retriangulation use the bounded Brown fixed-point inverse.
// PlaCamera's calibration() maps both tangential conventions to p1 along X.
// Returning no direction requests the usual Newton inverse as a fallback.
std::optional<placamera::Vector3> adaptiveDirection(const placamera::FramePinholeNumericState& camera,
                                                   const placamera::ImageCoordinate& pixel)
{
    const auto calibration = camera.calibration();
    const auto& intrinsics = camera.intrinsics();
    const auto& principal = calibration.principalPointDecomposition;
    const double u = principal ? (pixel.sample - principal->imageCenterX) - principal->cxOffset
                               : pixel.sample - calibration.cx;
    const double v = principal ? (pixel.line - principal->imageCenterY) - principal->cyOffset
                               : pixel.line - calibration.cy;
    const double yd = intrinsics.vAxisSign * v / intrinsics.focalY;
    const double xd = (intrinsics.uAxisSign * u - intrinsics.skew * yd) / intrinsics.focalX;
    double x = xd, y = yd;
    for (int iteration = 1; iteration <= 10; ++iteration)
    {
        const double r2 = x * x + y * y;
        const double r4 = r2 * r2;
        const double radial = 1.0 + calibration.k1 * r2 + calibration.k2 * r4 +
                              calibration.k3 * r4 * r2 + calibration.k4 * r4 * r4;
        if (!std::isfinite(radial) || std::abs(radial) < 1.0e-12)
            return std::nullopt;
        const double tangential = 1.0 + calibration.p3 * r2 + calibration.p4 * r4;
        const double xy = 2.0 * x * y;
        const double tx = calibration.p1 * (r2 + 2.0 * x * x) + calibration.p2 * xy;
        const double ty = calibration.p2 * (r2 + 2.0 * y * y) + calibration.p1 * xy;
        const double nextX = (xd - tangential * tx) / radial;
        const double nextY = (yd - tangential * ty) / radial;
        const double dx = nextX - x, dy = nextY - y;
        x = nextX;
        y = nextY;
        if (iteration >= 5 && dx * dx + dy * dy < 1.0e-10)
        {
            const auto& rotation = camera.pose().cameraToWorldRotation;
            placamera::Vector3 direction{};
            for (int i = 0; i < 3; ++i)
                direction[i] = rotation[3 * i] * x + rotation[3 * i + 1] * y + rotation[3 * i + 2];
            return direction; // The ray projector below normalizes once and is sign invariant.
        }
    }
    return std::nullopt;
}

// Intersect all measured rays at once. Work relative to one optical center
// so a large coordinate offset does not degrade a narrow baseline.
std::optional<placamera::GroundCoordinate> intersect(const TrackInput& track, const Cameras& cameras,
                                                    const CameraIndex& index, bool adaptive)
{
    const auto& first = cameras[index.at(track.observations.front().imageId)];
    const auto& center = first.pose().center;
    plamatrix::Matrix3d normal = plamatrix::Matrix3d::Zero();
    plamatrix::Vector3d rhs = plamatrix::Vector3d::Zero();
    for (const auto& observation : track.observations)
    {
        const auto& camera = cameras[index.at(observation.imageId)];
        auto direction = adaptive ? adaptiveDirection(camera, observation.pixel) : std::nullopt;
        if (!direction)
        {
            placamera::EvaluationOptions precision;
            precision.desiredPrecisionPixels = 1.0e-11;
            const auto ray = camera.imageToImagingLocus(observation.pixel, precision);
            if (!ray)
                return std::nullopt;
            direction = ray.value().direction;
        }
        const auto& d = *direction;
        const auto& origin = camera.pose().center;
        const double norm2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if (!(norm2 > 0.0) || !std::isfinite(norm2))
            return std::nullopt;
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                const double projection = (i == j ? 1.0 : 0.0) - d[i] * d[j] / norm2;
                normal(i, j) += projection;
                rhs(i) += projection * (origin[j] - center[j]);
            }
        }
    }
    const auto svd = normal.jacobiSvd<plamatrix::ComputeFullU | plamatrix::ComputeFullV>();
    if (svd.info() != plamatrix::Success || svd.singularValues()(2) <=
        3.0 * std::numeric_limits<double>::epsilon() * svd.singularValues()(0))
        return std::nullopt;
    const auto delta = svd.solve(rhs);
    if (!delta.allFinite())
        return std::nullopt;
    return placamera::GroundCoordinate{first.groundFrame(),
        {center[0] + delta(0), center[1] + delta(1), center[2] + delta(2)}};
}

struct Candidate
{
    const TrackInput* track;
    placamera::GroundCoordinate position;
    double squaredResidual = 0.0;
    double maximumResidual = 0.0;
    double accuracy = 0.0;
    bool insideSensorGate = true;
};

std::optional<Candidate> evaluate(const TrackInput& track, const placamera::GroundCoordinate& point,
                                  const Cameras& cameras, const CameraIndex& index)
{
    Candidate result{&track, point};
    plamatrix::Matrix3d information = plamatrix::Matrix3d::Zero();
    for (const auto& obs : track.observations)
    {
        const auto& camera = cameras[index.at(obs.imageId)];
        const auto projection = camera.groundToImage(point);
        const auto jacobian = geometry::projectPointJacobian(camera, point);
        if (!projection || !jacobian.succeeded())
            return std::nullopt;
        const auto& pixel = projection.value().image;
        const double residual = std::hypot(pixel.sample - obs.pixel.sample, pixel.line - obs.pixel.line) / obs.scale;
        if (!std::isfinite(residual))
            return std::nullopt;
        result.squaredResidual += residual * residual;
        result.maximumResidual = std::max(result.maximumResidual, residual);
        const auto& size = camera.imageSize();
        result.insideSensorGate &= residual <= 0.001 * (static_cast<double>(size.samples) + size.lines);

        // Visibility is tested in scale-normalized pixels. Depth observability
        // depends on the unweighted geometry of the projection Jacobians.
        for (const auto& row : *jacobian.value)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    information(i, j) += row[i] * row[j];
    }
    const auto svd = information.jacobiSvd<plamatrix::ComputeFullU | plamatrix::ComputeFullV>();
    if (svd.info() != plamatrix::Success)
        return std::nullopt;
    const auto& s = svd.singularValues();
    const double norm = std::hypot(s(0), s(1), s(2));
    if (norm > 0.0 && std::isfinite(norm))
        result.accuracy = s(2) / norm;
    return result;
}

std::vector<PointResult> refresh(const std::vector<TrackInput>& tracks, const CameraIndex& index,
                                 const FrameBundleResult& solved,
                                 const std::unordered_set<EntityId>& constrained, bool adaptive,
                                 bool useVariance = true, detail::TrialQuality* quality = nullptr)
{
    plasfm::detail::WorkTimer timer(&AttemptWork::structure, tracks.size());
    std::unordered_map<EntityId, const PointResult*> existing;
    for (const auto& point : solved.points)
        existing.emplace(point.id, &point);

    double squared = 0.0;
    std::size_t count = 0;
    std::vector<Candidate> candidates;
    candidates.reserve(tracks.size());
    for (const auto& track : tracks)
    {
        const auto found = existing.find(track.id);
        if (found == existing.end() && constrained.contains(track.id))
            continue;
        const auto point = found != existing.end()
            ? std::optional{found->second->position} : intersect(track, solved.cameras, index, adaptive);
        if (!point)
            continue;
        auto candidate = evaluate(track, *point, solved.cameras, index);
        if (!candidate)
            continue;
        // Deferred tracks must not increase their own acceptance threshold.
        if (found != existing.end())
        {
            squared += candidate->squaredResidual;
            count += track.observations.size();
        }
        candidates.push_back(std::move(*candidate));
    }
    if (useVariance && !count)
        return {};
    const double gate = useVariance
        ? std::max(1.0e-10, 3.0 * std::sqrt(squared / (static_cast<double>(count) + 1.0)))
        : std::numeric_limits<double>::infinity();
    if (adaptive)
    {
        // When the measured noise is very low, the inverse model's own
        // roundoff may exceed the gate. Retry only fresh candidates using
        // the tighter Newton inverse, without changing the residual limit.
        for (auto& candidate : candidates)
        {
            if (!candidate.insideSensorGate || candidate.maximumResidual <= gate ||
                existing.contains(candidate.track->id))
                continue;
            const auto point = intersect(*candidate.track, solved.cameras, index, false);
            if (!point)
                continue;
            if (const auto precise = evaluate(*candidate.track, *point, solved.cameras, index))
                candidate = *precise;
        }
    }
    std::erase_if(candidates, [gate](const Candidate& c) {
        return !c.insideSensorGate || c.maximumResidual > gate;
    });
    if (candidates.empty())
        return {};

    std::vector<double> accuracies;
    accuracies.reserve(candidates.size());
    for (const auto& candidate : candidates)
        accuracies.push_back(candidate.accuracy);
    auto median = accuracies.begin() + accuracies.size() / 2;
    std::nth_element(accuracies.begin(), median, accuracies.end());
    const double accuracyGate = std::clamp(0.1 * *median, 1.0e-6, 1.0e-4);
    std::erase_if(candidates, [accuracyGate](const Candidate& c) { return c.accuracy < accuracyGate; });

    // Where multiview tracks exist, use them to verify pair connectivity.
    // In a pair-only graph there is no such evidence to test.
    std::set<Pair> connected;
    for (const auto& candidate : candidates)
    {
        const auto& obs = candidate.track->observations;
        if (obs.size() < 3)
            continue;
        for (std::size_t i = 0; i < obs.size(); ++i)
            for (std::size_t j = i + 1; j < obs.size(); ++j)
                connected.insert(std::minmax(obs[i].imageId, obs[j].imageId));
    }
    std::vector<PointResult> points;
    std::vector<double> errorByView(quality ? index.size() : 0);
    std::vector<std::size_t> countByView(errorByView.size());
    points.reserve(candidates.size());
    for (const auto& candidate : candidates)
    {
        const auto& obs = candidate.track->observations;
        if (!connected.empty() && obs.size() == 2 &&
            !connected.contains(std::minmax(obs[0].imageId, obs[1].imageId)))
            continue;
        PointResult point{candidate.track->id, candidate.position, {}};
        for (const auto& measurement : obs)
            point.observationIds.push_back(measurement.id);
        points.push_back(std::move(point));
        if (quality && obs.size() >= std::min<std::size_t>(3, index.size()))
        {
            quality->accuracy += candidate.accuracy;
            ++quality->points;
            for (const auto& m : obs)
            {
                const auto i = index.at(m.imageId);
                const auto p = solved.cameras[i].groundToImage(candidate.position).value().image;
                const double e = std::hypot(p.sample - m.pixel.sample, p.line - m.pixel.line) / m.scale;
                errorByView[i] += e * e;
                ++countByView[i];
            }
        }
    }
    if (quality && quality->points)
    {
        quality->accuracy /= quality->points;
        for (std::size_t i = 0; i < countByView.size(); ++i)
            if (countByView[i])
                quality->worstCameraRms = std::max(quality->worstCameraRms,
                    std::sqrt(errorByView[i] / countByView[i]));
    }
    return points;
}

} // namespace

std::vector<PointResult> detail::growStructure(const std::vector<ImageInput>& images,
                                               const std::vector<TrackInput>& visible,
                                               const std::vector<PointResult>& previous,
                                               TrialQuality* quality)
{
    CameraIndex index;
    FrameBundleResult state;
    state.points = previous;
    for (const auto& image : images)
    {
        index.emplace(image.id, state.cameras.size());
        state.cameras.push_back(placamera::FramePinholeNumericState::fromModel(
            dynamic_cast<const placamera::FramePinholeModel&>(*image.camera)));
    }
    if (quality)
        *quality = {};
    return refresh(visible, index, state, {}, true, false, quality);
}

FrameBundleResult refineFrameStructure(const std::vector<ImageInput>& images,
                                       const std::vector<TrackInput>& activeTracks,
                                       const std::vector<TrackInput>& deferredTracks,
                                       const FrameBundleOptions& options, std::size_t passes)
{
    if (passes == 0 || activeTracks.empty())
        return failure(Status::InvalidInput, "structure refinement needs active tracks and a positive pass count");

    Problem all;
    all.images = images;
    all.tracks = activeTracks;
    all.tracks.insert(all.tracks.end(), deferredTracks.begin(), deferredTracks.end());
    FrameBundleResult invalid;
    if (!validate(all, &invalid.diagnostics))
    {
        invalid.status = Status::InvalidInput;
        return invalid;
    }
    CameraIndex index;
    for (std::size_t i = 0; i < images.size(); ++i)
    {
        const auto* model = dynamic_cast<const placamera::FramePinholeModel*>(images[i].camera.get());
        if (!model || model->pinholeDefinition().projectionModel() != placamera::FrameProjectionModel::Perspective ||
            model->acquisition().rollingShutterMode != placamera::RollingShutterMode::Disabled ||
            !model->acquisition().rollingShutter.isIdentity())
            return failure(Status::UnsupportedCameraModel, "structure refinement requires perspective global-shutter frames");
        index.emplace(images[i].id, i);
    }
    std::sort(all.tracks.begin(), all.tracks.end(), [](const auto& a, const auto& b) { return a.id < b.id; });
    std::unordered_set<EntityId> activeIds;
    for (const auto& track : activeTracks)
        activeIds.insert(track.id);
    std::unordered_set<EntityId> constrained(options.fixedTrackIds.begin(), options.fixedTrackIds.end());
    for (const auto& control : options.pointConstraints)
        constrained.insert(control.trackId);
    for (const auto& bar : options.scaleBars)
    {
        constrained.insert(bar.firstTrackId);
        constrained.insert(bar.secondTrackId);
    }
    for (const auto id : constrained)
        if (!activeIds.contains(id))
            return failure(Status::InvalidInput, "fixed and constrained tracks must be active in the first pass");
    for (const auto& track : all.tracks)
    {
        std::unordered_set<EntityId> views;
        for (const auto& obs : track.observations)
        {
            if (!views.insert(obs.imageId).second)
                return failure(Status::InvalidInput, "expected one measurement per track and view");
        }
        if (views.size() < 2)
            return failure(Status::InvalidInput, "each structure track must have at least two measured views");
    }

    FrameBundleOptions settings = options;
    std::vector<Diagnostic> history;
    for (std::size_t pass = 0; pass < passes; ++pass)
    {
        std::vector<TrackInput> active;
        active.reserve(activeIds.size());
        for (const auto& track : all.tracks)
            if (activeIds.contains(track.id))
                active.push_back(track);
        auto solved = solveFrameBundle(all.images, active, settings);
        if (!solved.succeeded())
        {
            if (solved.rejection)
                solved.rejection->refinementPass = pass + 1;
            solved.diagnostics.insert(solved.diagnostics.begin(), history.begin(), history.end());
            return solved;
        }
        if (solved.cameras.size() != images.size() || solved.points.empty())
            return failure(Status::Failed, "structure refinement did not produce usable geometry");

        solved.points = refresh(all.tracks, index, solved, constrained, settings.adaptiveCalibrationMask.has_value());
        if (solved.points.empty())
            return failure(Status::Failed, "no point survived structure refinement");
        activeIds.clear();
        for (const auto& point : solved.points)
            activeIds.insert(point.id);
        for (const auto id : constrained)
            if (!activeIds.contains(id))
                return failure(Status::Failed, "a fixed or constrained point failed geometric validation");
        history.insert(history.end(), solved.diagnostics.begin(), solved.diagnostics.end());
        history.push_back({DiagnosticSeverity::Info, "frame_structure_refreshed",
            "pass " + std::to_string(pass + 1) + " retained " + std::to_string(solved.points.size()) +
            " of " + std::to_string(all.tracks.size()) + " tracks"});
        if (pass + 1 == passes)
        {
            solved.diagnostics = std::move(history);
            return solved;
        }

        // Carry the published parameters and poses forward. Trial parameters
        // that were not committed must keep their strong prior on the next pass.
        if (settings.adaptiveCalibrationMask)
            settings.adaptiveCalibrationMask = solved.committedCalibrationMask;
        for (std::size_t i = 0; i < all.images.size(); ++i)
        {
            const auto& state = solved.cameras[i];
            auto model = state.toModel(state.instanceId(), state.definitionId());
            if (!model)
                return failure(Status::Failed, "adjusted camera could not be materialized");
            all.images[i].camera = model.value();
        }
        settings.pointSeeds.clear();
        for (const auto& point : solved.points)
            settings.pointSeeds.push_back({point.id, point.position.position});
    }
    return failure(Status::Failed, "structure refinement did not run");
}

} // namespace plasfm::bundle
