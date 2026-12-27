#include "quality.hpp"
#include "calibration.hpp"
#include "registration/evidence.hpp"
#include "components/reframe.hpp"
#include "bundle/policy.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <unordered_map>

namespace plasfm::detail
{
namespace
{
double quantile(const std::vector<double>& sorted, double fraction)
{
    if (sorted.empty())
        return 0;
    const double index = fraction * (sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(index);
    return std::lerp(sorted[lo], sorted[std::min(lo + 1, sorted.size() - 1)], index - lo);
}

double rms(const std::vector<double>& errors)
{
    return errors.empty() ? 0 : std::sqrt(std::inner_product(errors.begin(), errors.end(),
                                                             errors.begin(), 0.0) / errors.size());
}
} // namespace

bool validPolicy(const QualityPolicy& policy)
{
    return policy.maximumRelativeFocalDrift >= 0 && policy.maximumPointMeanPixels >= 0 && policy.maximumRmsPixels >= 0 &&
           policy.maximumP95Pixels >= 0 && policy.minimumMedianParallaxDegrees >= 0 &&
           policy.minimumMedianParallaxDegrees <= 90 && policy.inlierThresholdPixels > 0 &&
           std::isfinite(policy.inlierThresholdPixels) && policy.robustPairThresholdPixels > 0 &&
           std::isfinite(policy.robustPairThresholdPixels);
}

ReconstructionQuality measureQuality(const Problem& input, const std::vector<CameraResult>& cameras,
                                     const std::vector<PointResult>& points, const QualityPolicy& policy)
{
    ReconstructionQuality report;
    report.points = points.size();
    std::unordered_map<EntityId, const Observation*> observations;
    for (const auto& obs : input.observations)
        observations.emplace(obs.id, &obs);
    for (const auto& track : input.tracks)
        for (const auto& obs : track.observations)
            observations[obs.id] = &obs;
    std::unordered_map<EntityId, std::size_t> index;
    std::vector<std::vector<double>> errors(cameras.size()), parallax(cameras.size());
    for (const auto& camera : cameras)
    {
        index.emplace(camera.imageId, report.cameras.size());
        report.cameras.push_back({camera.imageId, camera.registered});
        report.registeredCameras += camera.registered;
    }
    // Failed initialization can publish no camera models. Still enumerate
    // every input image so callers can distinguish missing data from poor fit.
    for (const auto& image : input.images)
        if (!index.contains(image.id))
            report.cameras.push_back({image.id});
    for (std::size_t i = cameras.size(); i < report.cameras.size(); ++i)
        index.emplace(report.cameras[i].imageId, i);
    for (const auto& [id, obs] : observations)
        if (const auto it = index.find(obs->imageId); it != index.end())
            ++report.cameras[it->second].inputObservations;
    std::vector<double> residuals, angles;
    struct Ray
    {
        placamera::Vector3 direction;
        std::size_t camera;
        double smallestCosine = 1;
    };
    std::vector<Ray> rays;
    for (const auto& point : points)
    {
        rays.clear();
        double total = 0;
        double smallestCosine = 1;
        for (const auto id : point.observationIds)
        {
            const auto it = observations.find(id);
            if (it == observations.end() || !index.contains(it->second->imageId) ||
                index.at(it->second->imageId) >= cameras.size())
            {
                ++report.invalidProjections;
                continue;
            }
            const auto& obs = *it->second;
            const auto i = index.at(obs.imageId);
            const auto& camera = cameras[i];
            // Legacy pre-posed tracks can publish triangulated points without
            // marking cameras as newly registered. Measure those supplied poses too.
            if (!camera.model || !camera.pose)
            {
                ++report.invalidProjections;
                continue;
            }
            const auto pixel = camera.model->groundToImage(point.position);
            if (!pixel || !pixel.value().positiveDepth)
            {
                ++report.invalidProjections;
                continue;
            }
            const double error = std::hypot(pixel.value().image.sample - obs.pixel.sample,
                                            pixel.value().image.line - obs.pixel.line);
            auto ray = point.position.position;
            for (int k = 0; k < 3; ++k)
                ray[k] -= camera.pose->center[k];
            const double length = std::hypot(ray[0], ray[1], ray[2]);
            if (!std::isfinite(error) || !std::isfinite(length) || length <= 0)
            {
                ++report.invalidProjections;
                continue;
            }
            for (auto& x : ray)
                x /= length;
            // The supplementary angle is equally ill-conditioned.
            Ray current{ray, i};
            for (auto& other : rays)
            {
                const double cosine = std::abs(std::inner_product(
                    ray.begin(), ray.end(), other.direction.begin(), 0.0));
                current.smallestCosine = std::min(current.smallestCosine, cosine);
                other.smallestCosine = std::min(other.smallestCosine, cosine);
            }
            smallestCosine = std::min(smallestCosine, current.smallestCosine);
            rays.push_back(current);
            total += error;
            errors[i].push_back(error);
            residuals.push_back(error);
            report.cameras[i].inliers += error <= policy.inlierThresholdPixels;
        }
        if (rays.size() < 2)
            continue;
        report.pointMeanPixels += total / rays.size();
        constexpr double degrees = 180.0 / std::numbers::pi;
        angles.push_back(std::acos(smallestCosine) * degrees);
        for (const auto& ray : rays)
            parallax[ray.camera].push_back(std::acos(ray.smallestCosine) * degrees);
    }
    auto& reasons = report.rejectionReasons;
    if (angles.empty())
        reasons.emplace_back("no_measurable_points");
    else
        report.pointMeanPixels /= angles.size();
    if (report.invalidProjections || angles.size() != points.size())
        reasons.emplace_back("invalid_projections");
    std::sort(angles.begin(), angles.end());
    std::sort(residuals.begin(), residuals.end());
    report.projections = residuals.size();
    report.rmsPixels = rms(residuals);
    report.medianPixels = quantile(residuals, 0.5);
    report.p95Pixels = quantile(residuals, 0.95);
    report.medianParallaxDegrees = quantile(angles, 0.5);
    if (report.pointMeanPixels > policy.maximumPointMeanPixels)
        reasons.emplace_back("point_mean_exceeded");
    if (!std::isfinite(report.rmsPixels) || report.rmsPixels > policy.maximumRmsPixels)
        reasons.emplace_back("rms_exceeded");
    if (report.p95Pixels > policy.maximumP95Pixels)
        reasons.emplace_back("p95_exceeded");
    if (report.medianParallaxDegrees < policy.minimumMedianParallaxDegrees)
        reasons.emplace_back("insufficient_parallax");
    for (std::size_t i = 0; i < cameras.size(); ++i)
    {
        auto& camera = report.cameras[i];
        auto& local = errors[i];
        std::sort(local.begin(), local.end());
        camera.observations = local.size();
        camera.rmsPixels = rms(local);
        camera.medianPixels = quantile(local, 0.5);
        camera.p95Pixels = quantile(local, 0.95);
        std::sort(parallax[i].begin(), parallax[i].end());
        camera.medianParallaxDegrees = quantile(parallax[i], 0.5);
        if (camera.registered && camera.inliers < policy.minimumInliersPerCamera)
            reasons.push_back("insufficient_inliers_image_" + std::to_string(camera.imageId));
    }
    report.accepted = reasons.empty();
    return report;
}

void assess(const Problem& input, Result& result, const Options& options, AttemptMethod method)
{
    if (result.status == Status::InvalidInput || result.status == Status::UnsupportedCameraModel)
        return;
    auto record = [&] {
        result.attempts.push_back({method, result.status, true, result.initialPairId, result.initialImageIds,
            result.quality, result.diagnostics, result.effectiveIntrinsicMask, result.structureHistory,
            result.rejectedStructureStage, result.bundleRejections, std::nullopt,
            result.registrationFailures, {}, result.calibrationGroups});
    };
    if (result.status == Status::Cancelled)
    {
        record();
        return;
    }
    std::unordered_map<EntityId, EntityId> imageComponents, pointComponents;
    for (const auto& component : result.components)
    {
        for (const auto id : component.imageIds) imageComponents.emplace(id, component.id);
        for (const auto id : component.pointIds) pointComponents.emplace(id, component.id);
    }
    for (auto& camera : result.cameras)
        camera.componentId = camera.registered ? imageComponents[camera.imageId] : 0;
    for (auto& point : result.points)
        if (!point.componentId)
            point.componentId = pointComponents[point.id];
    // An opt-in recovery with several usable models publishes local axes.
    // PlaCamera can now reject a cross-model projection even if the original
    // unposed inputs used the same placeholder frame name.
    if (options.recoverComponents && method == AttemptMethod::Components && result.components.size() > 1)
    {
        const auto prefix = input.images.front().camera->groundFrame().value() + "/component_";
        std::unordered_map<EntityId, placamera::FrameId> frames;
        for (auto& camera : result.cameras)
        {
            if (!camera.registered || !camera.pose)
                continue;
            const auto* frame = dynamic_cast<const placamera::FramePinholeModel*>(camera.model.get());
            if (!frame)
                continue;
            const auto [it, inserted] = frames.try_emplace(camera.componentId, prefix + std::to_string(camera.componentId));
            camera.pose->frame = it->second;
            camera.model = components::detail::reframe(*frame, *camera.pose);
        }
        for (auto& point : result.points)
            if (const auto it = frames.find(point.componentId); it != frames.end())
                point.position.frame = it->second;
    }
    result.quality = measureQuality(input, result.cameras, result.points, options.quality);
    if (options.intrinsicPolicy == IntrinsicPolicy::Fixed || options.intrinsicPolicy == IntrinsicPolicy::Mask)
    {
        using Frame = placamera::FramePinholeModel;
        using Numeric = placamera::FramePinholeNumericState;
        std::unordered_map<EntityId, const ImageInput*> originals;
        for (const auto& image : input.images)
            originals.emplace(image.id, &image);
        for (const auto& camera : result.cameras)
        {
            const auto& image = *originals.at(camera.imageId);
            const auto mask = bundle::detail::groupMask(options, image.calibrationGroupId);
            const auto* before = dynamic_cast<const Frame*>(image.camera.get());
            const auto* after = dynamic_cast<const Frame*>(camera.model.get());
            if (before && (!after || !bundle::detail::respectsMask(
                    Numeric::fromModel(*before), Numeric::fromModel(*after), mask)))
            {
                result.quality.accepted = false;
                result.quality.rejectionReasons.push_back("locked_calibration_changed_image_" +
                                                          std::to_string(camera.imageId));
            }
        }
    }
    assessCalibration(input, result, options, method == AttemptMethod::Components);
    registration::detail::completeFailures(input, result);
    const auto& q = result.quality;
    if (result.succeeded() || result.status == Status::PartialSuccess)
    {
        if (!q.accepted)
        {
            result.status = Status::QualityRejected;
            std::erase_if(result.diagnostics, [](const Diagnostic& d) { return d.code == "sfm_completed"; });
            for (const auto& reason : q.rejectionReasons)
                result.diagnostics.push_back({DiagnosticSeverity::Error, "quality_rejected", reason});
        }
        for (const auto& f : result.registrationFailures)
            result.diagnostics.push_back({DiagnosticSeverity::Warning, "unregistered_image",
                "image_id=" + std::to_string(f.imageId) + " reason=" + f.reason +
                " independent_2d_3d=" + std::to_string(f.independentCorrespondences) +
                " inliers=" + (f.resectionAttempted ? std::to_string(f.geometricInliers) : "not_tested") +
                " final_shared_tracks=" + std::to_string(f.finalSharedTracks)});
        if (q.points && q.medianParallaxDegrees < 1.0)
            result.diagnostics.push_back({DiagnosticSeverity::Warning, "weak_parallax",
                "median triangulation angle below one degree, depth may be poorly constrained"});
    }
    record();
}
} // namespace plasfm::detail
