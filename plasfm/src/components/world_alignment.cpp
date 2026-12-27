#include "plasfm/world_alignment.hpp"
#include "reframe.hpp"
#include "plasfm/tracks/track_graph.hpp"

#include <placamera/frame_camera.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <unordered_map>
#include <unordered_set>

namespace plasfm
{
namespace
{
using Frame = placamera::FramePinholeModel;
using Vector = placamera::Vector3;

bool positive(double x)
{
    return x > 0 && std::isfinite(x);
}

bool finitePoint(const Vector& v)
{
    return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
}

// The initial isotropic fit uses the average positional variance or precision.
// Preserve the full covariance, correlations and rotation terms for PlaBundle.
double positionWeight(const plabundle::CameraPosePrior& prior)
{
    using Uncertainty = plabundle::PosePriorUncertainty;
    if (prior.uncertainty == Uncertainty::IndependentSigmas)
        return 1.0 / prior.positionSigmaMeters / prior.positionSigmaMeters;
    const auto& a = prior.uncertaintyMatrix;
    if (prior.uncertainty == Uncertainty::Covariance)
        return 3.0 / (a[21] + a[28] + a[35]);
    double sum = 0;
    for (int row = 0; row < 6; ++row)
        for (int col = 3; col < 6; ++col)
            sum += a[6 * row + col] * a[6 * row + col];
    return sum / 3.0;
}
} // namespace

WorldAlignmentResult alignFreeNetwork(const Problem& input, const Result& network, const Constraints& controls,
    const placamera::FrameId& worldFrame, const WorldAlignmentOptions& options, const Callbacks& callbacks)
{
    WorldAlignmentResult out;
    const auto fail = [&](const char* code, const std::string& why, Status status = Status::InvalidInput) {
        out.status = status;
        out.diagnostics.push_back({DiagnosticSeverity::Error, code, why});
        if (callbacks.onDiagnostic)
            callbacks.onDiagnostic(DiagnosticSeverity::Error, why);
        return std::move(out);
    };
    const auto cancel = [&] {
        out.status = Status::Cancelled;
        return std::move(out);
    };
    if (callbacks.cancelled())
        return cancel();
    if (!network.succeeded() || !network.quality.accepted || network.components.size() != 1 ||
        network.cameras.size() != input.images.size() || network.points.empty() || !validate(input))
        return fail("alignment_network_invalid", "provide the original input and one complete, accepted free network");
    if (!(options.maximumResidualMeters >= 0) || !(options.minimumShapeRatio >= 0 && options.minimumShapeRatio <= 1))
        return fail("alignment_threshold_invalid", "residual limit must be nonnegative and shape ratio in [0, 1]");
    if (!controls.fixedCameraIds.empty())
        return fail("alignment_missing_world_pose", "a fixed image ID alone supplies no measured world pose");

    std::unordered_map<EntityId, const PointResult*> points;
    std::unordered_map<EntityId, const CameraResult*> cameras;
    const auto& component = network.components.front();
    for (const auto& c : network.cameras)
        if (!c.registered || !c.pose || !c.model || c.componentId != component.id ||
            !finitePoint(c.pose->center) || !cameras.emplace(c.imageId, &c).second)
            return fail("alignment_camera_invalid", "expected unique registered cameras in the same component");
    for (const auto& p : network.points)
        if (!p.id || p.componentId != component.id || p.observationIds.size() < 2 ||
            p.position.frame != network.cameras.front().pose->frame ||
            !finitePoint(p.position.position) || !points.emplace(p.id, &p).second)
            return fail("alignment_point_invalid", "expected unique, supported free-network points in one frame");

    std::vector<components::SimilarityCorrespondence> pairs;
    std::unordered_set<EntityId> seenPoints, seenCameras;
    const auto add = [&](EntityId id, bool cameraCenter, const Vector& target, double weight) {
        if (!finitePoint(target) || !positive(weight))
            return false;
        if (cameraCenter ? !cameras.contains(id) : !points.contains(id) || !seenPoints.insert(id).second)
            return false;
        const auto& source = cameraCenter ? cameras.at(id)->pose->center : points.at(id)->position.position;
        pairs.push_back({id, source, target, weight});
        out.references.push_back({id, cameraCenter, weight, 0});
        return true;
    };
    for (const auto& p : controls.fixedPoints)
        if (!add(p.trackId, false, p.point, 1))
            return fail("alignment_control_invalid", "fixed point must identify a unique reconstructed track");
    for (const auto& p : controls.pointConstraints)
        if (!positive(p.sigmaMeters) || !add(p.trackId, false, p.point, p.weight / p.sigmaMeters / p.sigmaMeters))
            return fail("alignment_control_invalid", "check track ID, point, weight and positional sigma");
    for (const auto& p : controls.posePriors)
    {
        if (!cameras.contains(p.imageId) || !seenCameras.insert(p.imageId).second ||
            !plabundle::validateCameraPosePrior(p.prior))
            return fail("alignment_prior_invalid", "expected a valid pose prior on a unique registered image");
        if (p.prior.components != plabundle::PosePriorComponents::Rotation &&
            !add(p.imageId, true, p.prior.cameraCenter, positionWeight(p.prior)))
            return fail("alignment_prior_invalid", "invalid camera position or uncertainty");
    }
    for (const auto& bar : controls.scaleBars)
        if (!points.contains(bar.firstTrackId) || !points.contains(bar.secondTrackId) ||
            bar.firstTrackId == bar.secondTrackId || !positive(bar.sigmaMeters) ||
            !positive(bar.distanceMeters) || !positive(bar.weight))
            return fail("alignment_bar_invalid", "expected two known endpoints and positive distance, weight and sigma");
    if (pairs.size() < 3)
        return fail("alignment_insufficient_positions", "at least three non-collinear point or camera positions are required");

    // Hard points get the strongest positional weight during initialization and
    // are pinned exactly when the aligned network is adjusted.
    double strongest = 0;
    for (const auto& pair : pairs)
        strongest = std::max(strongest, pair.weight);
    for (std::size_t i = 0; i < pairs.size(); ++i)
    {
        pairs[i].weight = i < controls.fixedPoints.size() ? 1.0 : pairs[i].weight / strongest;
        out.references[i].weight = pairs[i].weight;
    }
    out.fit = components::fitSimilarity(pairs);
    if (!out.fit.succeeded || out.fit.shapeRatio < options.minimumShapeRatio)
        return fail("alignment_degenerate", out.fit.succeeded ? "nearly collinear control geometry" : out.fit.message,
                    Status::Failed);
    bool accepted = true;
    for (std::size_t i = 0; i < pairs.size(); ++i)
    {
        const auto a = out.fit.transform.apply(pairs[i].source);
        const auto& b = pairs[i].target;
        const double r = std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
        out.references[i].residualMeters = r;
        accepted = accepted && std::isfinite(r) && r <= options.maximumResidualMeters;
    }
    if (!accepted)
        return fail("alignment_residual_exceeded", "a reference exceeds the specified metric residual limit",
                    Status::QualityRejected);

    Problem aligned;
    aligned.constraints = controls;
    aligned.images = input.images;
    for (auto& image : aligned.images)
    {
        if (callbacks.cancelled())
            return cancel();
        if (!cameras.contains(image.id))
            return fail("alignment_image_mismatch", "input and network image IDs differ");
        const auto& c = *cameras.at(image.id);
        const auto* frame = dynamic_cast<const Frame*>(c.model.get());
        if (!frame || frame->imageId() != image.sourceId || c.pose->frame != network.cameras.front().pose->frame ||
            frame->acquisition().rollingShutterMode != placamera::RollingShutterMode::Disabled ||
            !frame->acquisition().rollingShutter.isIdentity() ||
            frame->pinholeDefinition().projectionModel() != placamera::FrameProjectionModel::Perspective)
            return fail("alignment_frame_mismatch", "expected matching global-shutter perspective cameras in one frame");
        image.camera = components::detail::reframe(*frame, out.fit.transform.applyPose(*c.pose, worldFrame));
    }

    TrackGraphResult graph;
    if (!input.verifiedPairs.empty())
    {
        graph = buildTrackGraph(input.observations, input.verifiedPairs, callbacks);
        if (graph.cancelled)
            return cancel();
        if (!graph.succeeded())
            return fail("alignment_tracks_invalid", "could not recover input track membership");
    }
    const auto& tracks = input.verifiedPairs.empty() ? input.tracks : graph.tracks;
    std::unordered_map<EntityId, const Observation*> observations;
    for (const auto& track : tracks)
        for (const auto& obs : track.observations)
            observations.emplace(obs.id, &obs);
    for (const auto& p : network.points)
    {
        if (callbacks.cancelled())
            return cancel();
        TrackInput track{p.id, {}};
        for (const auto id : p.observationIds)
        {
            auto it = observations.find(id);
            if (it == observations.end() || it->second->trackId != p.id)
                return fail("alignment_observation_mismatch", "point observations must belong to the original track");
            track.observations.push_back(*it->second);
            observations.erase(it);
        }
        aligned.tracks.push_back(std::move(track));
        const auto xyz = out.fit.transform.apply(p.position.position);
        if (!finitePoint(xyz))
            return fail("alignment_point_invalid", "transformed point is not finite");
        aligned.pointSeeds.push_back({p.id, xyz});
    }
    if (!validate(aligned, &out.diagnostics))
        return fail("alignment_problem_invalid", "transformed network failed validation");
    out.aligned.emplace(std::move(aligned));
    out.status = Status::Success;
    return out;
}
} // namespace plasfm
