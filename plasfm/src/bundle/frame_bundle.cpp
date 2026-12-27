#include "plasfm/bundle/frame_bundle.hpp"
#include "frame_refinement.hpp"
#include "policy.hpp"

#include <plabundle/solver.h>
#include "../work.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>
#include <unordered_map>

namespace plasfm::bundle
{

namespace
{

bool finitePoint(const std::array<double, 3>& point) noexcept
{
    return std::all_of(point.begin(), point.end(), [](double value) {
        return std::isfinite(value);
    });
}

double distance(const std::array<double, 3>& first,
                const std::array<double, 3>& second) noexcept
{
    const double dx = first[0] - second[0];
    const double dy = first[1] - second[1];
    const double dz = first[2] - second[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

} // namespace

bool detail::compatibleSensors(const placamera::FramePinholeNumericState& a,
                               const placamera::FramePinholeNumericState& b)
{
    return a.projectionModel() == placamera::FrameProjectionModel::Perspective &&
           b.projectionModel() == a.projectionModel() && b.calibration() == a.calibration() &&
           b.pixelConvention() == a.pixelConvention() &&
           b.intrinsics().uAxisSign == a.intrinsics().uAxisSign &&
           b.intrinsics().vAxisSign == a.intrinsics().vAxisSign &&
           b.distortion().tangentialConvention == a.distortion().tangentialConvention &&
           b.imageSize().samples == a.imageSize().samples && b.imageSize().lines == a.imageSize().lines;
}

bool detail::respectsMask(const placamera::FramePinholeNumericState& before,
                          const placamera::FramePinholeNumericState& after, const Mask& mask)
{
    using Parameter = plabundle::IntrinsicParameter;
    const auto active = [&](Parameter p) { return mask[static_cast<std::size_t>(p)]; };
    const auto& a = before.intrinsics();
    const auto& b = after.intrinsics();
    if (before.projectionModel() != after.projectionModel() || before.pixelConvention() != after.pixelConvention() ||
        a.uAxisSign != b.uAxisSign || a.vAxisSign != b.vAxisSign ||
        a.pixelPitch != b.pixelPitch || a.projection != b.projection || a.axes != b.axes ||
        before.distortion().tangentialConvention != after.distortion().tangentialConvention)
        return false;

    // PlaCamera stores fx = f + b1 and fy = f. Either focal or aspect
    // refinement can therefore change the coefficients of this decomposition.
    const auto original = before.calibration();
    auto candidate = after.calibration();
    if (active(Parameter::FocalLength) || active(Parameter::FocalAspectRatio))
    {
        candidate.f = original.f;
        candidate.b1 = original.b1;
    }
    else if (a.focalX != b.focalX || a.focalY != b.focalY)
        return false;
    if (active(Parameter::PrincipalPointX))
    {
        candidate.cx = original.cx;
        if (candidate.principalPointDecomposition && original.principalPointDecomposition)
            candidate.principalPointDecomposition->cxOffset = original.principalPointDecomposition->cxOffset;
    }
    if (active(Parameter::PrincipalPointY))
    {
        candidate.cy = original.cy;
        if (candidate.principalPointDecomposition && original.principalPointDecomposition)
            candidate.principalPointDecomposition->cyOffset = original.principalPointDecomposition->cyOffset;
    }
    if (active(Parameter::RadialK1)) candidate.k1 = original.k1;
    if (active(Parameter::RadialK2)) candidate.k2 = original.k2;
    if (active(Parameter::RadialK3)) candidate.k3 = original.k3;
    if (active(Parameter::RadialK4)) candidate.k4 = original.k4;
    if (active(Parameter::TangentialP1)) candidate.p1 = original.p1;
    if (active(Parameter::TangentialP2)) candidate.p2 = original.p2;
    if (active(Parameter::TangentialP3)) candidate.p3 = original.p3;
    if (active(Parameter::TangentialP4)) candidate.p4 = original.p4;
    if (active(Parameter::SkewB2)) candidate.b2 = original.b2;
    return candidate == original;
}

const placamera::FramePinholeNumericState* detail::calibrationSource(const FrameBundleResult& solution,
                                                                   EntityId group)
{
    const auto mask = solution.committedGroupMasks.find(group);
    if (mask == solution.committedGroupMasks.end() || !hasParameters(mask->second))
        return nullptr;
    const auto& groups = solution.calibrationGroupIds;
    const auto it = std::find(groups.begin(), groups.end(), group);
    if (it == groups.end())
        return nullptr;
    return &solution.cameras.at(static_cast<std::size_t>(it - groups.begin()));
}

bool detail::applyCalibration(std::vector<ImageInput>& images, const FrameBundleResult& solution)
{
    if (!hasParameters(solution.committedCalibrationMask))
        return true;
    if (solution.cameras.empty())
        return false;
    for (auto& image : images)
    {
        const auto* source = calibrationSource(solution, image.calibrationGroupId);
        if (!source)
            continue;
        const auto& shared = *source;
        const auto* frame = dynamic_cast<const placamera::FramePinholeModel*>(image.camera.get());
        if (!frame)
            return false;
        auto state = placamera::FramePinholeNumericState::fromModel(*frame);
        copyCalibration(state, shared);
        auto model = state.toModel(state.instanceId(), state.definitionId());
        if (!model)
            return false;
        image.camera = model.value();
    }
    return true;
}

FrameBundleResult solveFrameBundle(const std::vector<ImageInput>& images,
                                   const std::vector<TrackInput>& tracks,
                                   const FrameBundleOptions& options)
{
    return detail::adjustFrames(images, tracks, options, detail::CalibrationStage::Full);
}

FrameBundleResult detail::adjustFrames(const std::vector<ImageInput>& images,
                                       const std::vector<TrackInput>& tracks,
                                       const FrameBundleOptions& options, CalibrationStage stage)
{
    FrameBundleResult output;
    if (options.callbacks.cancelled())
    {
        output.status = Status::Cancelled;
        return output;
    }
    if (images.size() < 2 || tracks.empty() ||
        options.anchorCameraIndex >= images.size() ||
        options.scaleCameraIndex >= images.size() ||
        options.anchorCameraIndex == options.scaleCameraIndex)
    {
        output.status = Status::InvalidInput;
        output.diagnostics.push_back({DiagnosticSeverity::Error,
                                      "invalid_frame_bundle_input",
                                      "frame BA requires at least two distinct cameras and non-empty tracks"});
        return output;
    }

    std::vector<placamera::FramePinholeNumericState> cameras;
    cameras.reserve(images.size());
    std::unordered_map<EntityId, int> cameraIndices;
    cameraIndices.reserve(images.size());
    for (std::size_t index = 0; index < images.size(); ++index)
    {
        const auto* frame = dynamic_cast<const placamera::FramePinholeModel*>(images[index].camera.get());
        if (frame == nullptr)
        {
            output.status = Status::UnsupportedCameraModel;
            output.diagnostics.push_back({DiagnosticSeverity::Error,
                                          "unsupported_frame_bundle_camera",
                                          "PlaBundle frame BA currently requires FramePinholeModel cameras"});
            return output;
        }
        cameras.push_back(placamera::FramePinholeNumericState::fromModel(*frame));
        cameraIndices.emplace(images[index].id, static_cast<int>(index));
    }

    plabundle::Problem problem;
    problem.cameras = cameras;
    auto invalid = [&](const std::string& message) {
        output.status = Status::InvalidInput;
        output.diagnostics.push_back({DiagnosticSeverity::Error, "invalid_bundle_constraints", message});
        return output;
    };
    // Solver group indices are dense ints. Keep public IDs intact even when
    // only part of the sensor set participates in a pair trial.
    std::map<EntityId, int> groups;
    std::map<EntityId, std::size_t> representative;
    auto selectedMask = options.intrinsicMask;
    if (!options.intrinsicGroupMasks.empty())
    {
        if (options.adaptiveCalibrationMask)
            return invalid("explicit group masks cannot be combined with adaptive calibration");
        selectedMask = Mask{};
    }
    for (std::size_t i = 0; i < images.size(); ++i)
    {
        const auto id = images[i].calibrationGroupId;
        output.calibrationGroupIds.push_back(id);
        const auto [group, inserted] = groups.try_emplace(id, static_cast<int>(groups.size()));
        problem.cameraCalibrationGroupIds.push_back(group->second);
        if (inserted)
            representative.emplace(id, i);
        if (!options.intrinsicGroupMasks.empty())
        {
            const auto overrideMask = options.intrinsicGroupMasks.find(id);
            const auto mask = overrideMask != options.intrinsicGroupMasks.end()
                ? overrideMask->second : options.intrinsicMask.value_or(Mask{});
            if (!validMask(mask))
                return invalid("unsupported calibration group mask");
            output.committedGroupMasks[id] = mask;
            problem.calibrationGroupMasks[group->second] = mask;
            for (std::size_t j = 0; j < mask.size(); ++j)
                (*selectedMask)[j] |= mask[j];
        }
    }
    const auto compatibleGroups = [&]() {
        for (std::size_t i = 0; i < images.size(); ++i)
            if (!compatibleSensors(cameras[representative.at(images[i].calibrationGroupId)], cameras[i]))
                return false;
        return true;
    };
    if (!options.posePriors.empty())
    {
        problem.cameraPosePriors.resize(images.size());
        for (const auto& entry : options.posePriors)
        {
            const auto it = cameraIndices.find(entry.imageId);
            if (it == cameraIndices.end() || problem.cameraPosePriors[it->second] ||
                !plabundle::validateCameraPosePrior(entry.prior))
                return invalid("unknown image, duplicate or invalid camera pose prior");
            problem.cameraPosePriors[it->second] = entry.prior;
        }
    }
    if (!options.automaticGauge)
        problem.fixedCameraIndices.push_back(static_cast<int>(options.anchorCameraIndex));
    const bool refineScalePose = !options.automaticGauge && options.refineScaleCameraPose && options.refineCameraPose &&
                                 options.pointConstraints.empty() && options.fixedTrackIds.empty() &&
                                 options.scaleBars.empty() && options.posePriors.empty();
    if (!options.automaticGauge && !refineScalePose)
    {
        problem.fixedCameraIndices.push_back(static_cast<int>(options.scaleCameraIndex));
    }
    for (const EntityId imageId : options.fixedCameraIds)
    {
        const auto camera = cameraIndices.find(imageId);
        if (camera == cameraIndices.end())
            return invalid("fixed camera ID is not present in this adjustment");
        problem.fixedCameraIndices.push_back(camera->second);
    }
    std::sort(problem.fixedCameraIndices.begin(), problem.fixedCameraIndices.end());
    problem.fixedCameraIndices.erase(
        std::unique(problem.fixedCameraIndices.begin(), problem.fixedCameraIndices.end()),
        problem.fixedCameraIndices.end());
    // PlaBundle's online Schur path updates the scale camera on the
    // fixed-radius sphere about the anchor, leaving exactly seven gauge
    // constraints while permitting the relative pose to improve.
    if (!options.automaticGauge)
    {
        problem.gauge.policy = refineScalePose ? plabundle::GaugePolicy::CallerManaged
                                               : plabundle::GaugePolicy::RequireExplicitGauge;
        problem.gauge.referenceAnchorCameraIndex = static_cast<int>(options.anchorCameraIndex);
        problem.gauge.referenceScaleCameraIndex = static_cast<int>(options.scaleCameraIndex);
        problem.gauge.referenceBaseline = distance(
            cameras[options.anchorCameraIndex].pose().center,
            cameras[options.scaleCameraIndex].pose().center);
        if (!(problem.gauge.referenceBaseline > 0.0) || !std::isfinite(problem.gauge.referenceBaseline))
        {
            output.status = Status::InvalidInput;
            output.diagnostics.push_back({DiagnosticSeverity::Error,
                                          "degenerate_frame_bundle_gauge",
                                          "the anchor and scale cameras must have a finite non-zero baseline"});
            return output;
        }
    }

    std::vector<EntityId> trackIds;
    std::vector<std::vector<EntityId>> trackObservationIds;
    std::unordered_map<EntityId, std::array<double, 3>> pointSeeds;
    for (const FrameBundlePointSeed& seed : options.pointSeeds)
    {
        if (seed.trackId != 0 && finitePoint(seed.point))
        {
            pointSeeds.emplace(seed.trackId, seed.point);
        }
    }
    std::unordered_map<EntityId, FrameBundlePointConstraint> pointConstraints;
    for (const FrameBundlePointConstraint& constraint : options.pointConstraints)
    {
        if (constraint.trackId == 0 || !finitePoint(constraint.point) ||
            !std::isfinite(constraint.sigmaMeters) || constraint.sigmaMeters <= 0.0 ||
            !std::isfinite(constraint.weight) || constraint.weight <= 0.0 ||
            !pointConstraints.emplace(constraint.trackId, constraint).second)
        {
            output.status = Status::InvalidInput;
            output.diagnostics.push_back({DiagnosticSeverity::Error, "invalid_frame_point_constraint",
                "expected one finite control per track with positive sigma and weight"});
            return output;
        }
    }
    const std::unordered_set<EntityId> fixedTrackIds(options.fixedTrackIds.begin(), options.fixedTrackIds.end());
    trackIds.reserve(tracks.size());
    trackObservationIds.reserve(tracks.size());
    std::size_t processed = 0;
    for (const TrackInput& track : tracks)
    {
        if (processed++ % 256 == 0 && options.callbacks.cancelled())
        {
            output.status = Status::Cancelled;
            return output;
        }
        if (track.observations.size() < 2)
        {
            continue;
        }

        std::optional<std::array<double, 3>> initialPoint;
        const auto seededPoint = pointSeeds.find(track.id);
        if (seededPoint != pointSeeds.end())
        {
            initialPoint = seededPoint->second;
        }
        for (std::size_t first = 0; first < track.observations.size() && !initialPoint; ++first)
        {
            for (std::size_t second = first + 1; second < track.observations.size(); ++second)
            {
                const auto firstCamera = cameraIndices.find(track.observations[first].imageId);
                const auto secondCamera = cameraIndices.find(track.observations[second].imageId);
                if (firstCamera == cameraIndices.end() || secondCamera == cameraIndices.end() ||
                    firstCamera->second == secondCamera->second)
                {
                    continue;
                }
                const auto triangulation = placamera::FramePinholeNumericState::triangulatePair(
                    cameras[static_cast<std::size_t>(firstCamera->second)],
                    track.observations[first].pixel,
                    cameras[static_cast<std::size_t>(secondCamera->second)],
                    track.observations[second].pixel);
                if (triangulation)
                {
                    initialPoint = triangulation.value().point.position;
                    break;
                }
            }
        }
        if (!initialPoint || !finitePoint(*initialPoint))
        {
            continue;
        }

        plabundle::Track bundleTrack;
        bundleTrack.initialPoint = *initialPoint;
        for (const Observation& observation : track.observations)
        {
            const auto camera = cameraIndices.find(observation.imageId);
            if (camera == cameraIndices.end())
            {
                continue;
            }
            bundleTrack.observations.push_back(
                {camera->second,
                 observation.pixel.sample,
                 observation.pixel.line,
                 1.0,
                 std::max(1.0e-12, observation.scale)});
        }
        if (bundleTrack.observations.size() < 2)
        {
            continue;
        }
        const auto pointConstraint = pointConstraints.find(track.id);
        if (pointConstraint != pointConstraints.end())
        {
            plabundle::ControlPointConstraint constraint;
            constraint.point = pointConstraint->second.point;
            constraint.sigmaMeters = pointConstraint->second.sigmaMeters;
            constraint.weight = pointConstraint->second.weight;
            bundleTrack.controlPointConstraints.push_back(constraint);
        }
        const int bundleTrackIndex = static_cast<int>(problem.tracks.size());
        problem.tracks.push_back(std::move(bundleTrack));
        if (fixedTrackIds.contains(track.id))
        {
            problem.fixedTrackIndices.push_back(bundleTrackIndex);
        }
        trackIds.push_back(track.id);
        std::vector<EntityId> observationIds;
        observationIds.reserve(track.observations.size());
        for (const Observation& observation : track.observations)
        {
            observationIds.push_back(observation.id);
        }
        trackObservationIds.push_back(std::move(observationIds));
    }

    std::unordered_map<EntityId, int> trackIndices;
    if (!options.scaleBars.empty() || !fixedTrackIds.empty() || !pointConstraints.empty())
    {
        for (std::size_t i = 0; i < trackIds.size(); ++i)
            trackIndices.emplace(trackIds[i], static_cast<int>(i));
        for (const auto id : fixedTrackIds)
            if (!trackIndices.contains(id) || pointConstraints.contains(id))
                return invalid("fixed point missing or also specified as a soft control");
        for (const auto& entry : pointConstraints)
            if (!trackIndices.contains(entry.first))
                return invalid("control point missing from this adjustment");
        for (const auto& bar : options.scaleBars)
        {
            if (!trackIndices.contains(bar.firstTrackId) || !trackIndices.contains(bar.secondTrackId) ||
                bar.firstTrackId == bar.secondTrackId || !(bar.distanceMeters > 0) || !(bar.sigmaMeters > 0) ||
                !(bar.weight > 0) || !std::isfinite(bar.distanceMeters) || !std::isfinite(bar.sigmaMeters) ||
                !std::isfinite(bar.weight))
                return invalid("scale bar needs two distinct active tracks, positive distance, sigma and weight");
            problem.scaleBarConstraints.push_back({trackIndices.at(bar.firstTrackId),
                trackIndices.at(bar.secondTrackId), bar.distanceMeters, bar.sigmaMeters, bar.weight});
        }
    }

    if (problem.tracks.empty())
    {
        output.status = Status::Failed;
        output.diagnostics.push_back({DiagnosticSeverity::Warning,
                                      "no_triangulatable_tracks",
                                      "no track supplied a supported, finite initial point for frame BA"});
        return output;
    }

    plabundle::SolveOptions solverOptions;
    solverOptions.backend.requested = plabundle::Backend::PlaMatrixCpu;
    solverOptions.backend.allowFallback = false;
    if (stage == CalibrationStage::Growth)
    {
        // Adding a view changes how the residuals are distributed across
        // tracks. Check the objective weighted by observation scale below.
        // Keep the finite-value, valid-track and constraint quality gates.
        solverOptions.quality.maxAcceptedRmsGrowth = 0.0;
    }
    solverOptions.calibration.refineCameraPose = options.refineCameraPose;
    solverOptions.calibration.refineSharedFocalLength = options.refineSharedIntrinsics;
    if (selectedMask)
    {
        if (options.adaptiveCalibrationMask)
        {
            output.status = Status::InvalidInput;
            output.diagnostics.push_back({DiagnosticSeverity::Error, "conflicting_calibration_masks",
                "explicit intrinsic selection cannot be combined with adaptive calibration"});
            return output;
        }
        auto& calibration = solverOptions.calibration;
        const auto& mask = *selectedMask;
        if (!validMask(mask))
            return invalid("intrinsic mask must enable focal length, select only K1, or be empty");
        calibration.hasTrustedSharedFocalPrior = !mask[0] && mask[4];
        calibration.useSharedIntrinsicParameterMask = true;
        calibration.sharedIntrinsicParameterMask = mask;
        calibration.refineSharedFocalLength = mask[0];
        calibration.refineSharedFocalAspectRatio = mask[1];
        calibration.refineSharedPrincipalPoint = mask[2] || mask[3];
        calibration.refineSharedRadialDistortion = mask[4] || mask[5] || mask[6] || mask[7] || mask[8];
        calibration.refineSharedHighOrderDistortion = mask[5] || mask[6] || mask[7] || mask[8];
        calibration.refineSharedMetashapeParameters = mask[9] || mask[10] || mask[11] || mask[12];
        if (hasParameters(mask) && !compatibleGroups())
        {
            output.status = Status::InvalidInput;
            output.diagnostics.push_back({DiagnosticSeverity::Error, "inconsistent_shared_calibration",
                "masked calibration requires compatible cameras within each sensor group"});
            return output;
        }
    }
    if (options.adaptiveCalibrationMask)
    {
        using Parameter = plabundle::IntrinsicParameter;
        auto& calibration = solverOptions.calibration;
        calibration.refineSharedFocalLength = true;
        calibration.refineSharedPrincipalPoint = true;
        calibration.refineSharedRadialDistortion = true;
        calibration.refineSharedHighOrderDistortion = true;
        calibration.useSharedIntrinsicParameterMask = true;
        auto& mask = calibration.sharedIntrinsicParameterMask;
        mask.fill(false);
        for (const auto field : {Parameter::FocalLength, Parameter::RadialK1, Parameter::RadialK2})
            mask[static_cast<std::size_t>(field)] = true;
        if (stage == CalibrationStage::Full)
            for (const auto field : {Parameter::PrincipalPointX, Parameter::PrincipalPointY,
                                     Parameter::RadialK3, Parameter::TangentialP1, Parameter::TangentialP2})
                mask[static_cast<std::size_t>(field)] = true;
        for (std::size_t i = 0; i < mask.size(); ++i)
        {
            if ((*options.adaptiveCalibrationMask)[i] && !mask[i])
            {
                output.status = Status::InvalidInput;
                output.diagnostics.push_back({DiagnosticSeverity::Error, "invalid_adaptive_parameters",
                    "the previous mask contains a parameter outside the adaptive calibration model"});
                return output;
            }
        }
        if (!compatibleGroups())
        {
            output.status = Status::InvalidInput;
            output.diagnostics.push_back({DiagnosticSeverity::Error, "inconsistent_shared_calibration",
                "adaptive calibration requires compatible cameras within each sensor group"});
            return output;
        }
        // Trial parameters influence the normal equations, but only
        // significant changes become part of the published calibration.
        calibration.useReferenceCalibrationTransitionPrior = true;
        calibration.referencePreviousIntrinsicParameterMask = *options.adaptiveCalibrationMask;
    }
    solverOptions.solver.maxIterations = std::max(1, options.maxIterations);
    solverOptions.solver.numThreads = std::max(1, options.threadCount);
    solverOptions.solver.enablePointFilter = options.enablePointFilter;
    if (options.huberScalePixels > 0)
    {
        solverOptions.solver.imageRobustLoss = plabundle::ImageRobustLoss::Huber;
        solverOptions.solver.imageRobustLossScalePixels = options.huberScalePixels;
    }
    solverOptions.solver.useReferenceOnlineSchur = refineScalePose;
    solverOptions.solver.logIterationProgress = false;

    const auto& callbacks = options.callbacks;
    if (!callbacks.report(Stage::BundleAdjustment, WorkUnit::BundleIterations, 0, solverOptions.solver.maxIterations))
    {
        output.status = Status::Cancelled;
        return output;
    }
    plasfm::detail::WorkTimer timer(nullptr, tracks.size());
    if (callbacks.shouldCancel || callbacks.onWork || plasfm::detail::AttemptTimer::active)
        solverOptions.solver.progressCallback = [&](const plabundle::IterationSummary& step) {
            timer.iteration();
            return callbacks.report(Stage::BundleAdjustment, WorkUnit::BundleIterations,
                                    step.currentIteration, step.maxIterations);
        };
    const plabundle::Result solved = plabundle::Solver().solve(problem, solverOptions);
    if (callbacks.cancelled() || solved.status == plabundle::SolveStatus::Cancelled)
    {
        output.status = Status::Cancelled;
        return output;
    }
    output.initialCost = solved.plaMatrix.initialCost;
    output.finalCost = solved.plaMatrix.finalCost;
    if (stage == CalibrationStage::Growth && solved.usable() &&
        (!std::isfinite(output.initialCost) || !std::isfinite(output.finalCost) ||
         output.finalCost > output.initialCost + 1.0e-12 * std::max(1.0, output.initialCost)))
    {
        output.diagnostics.push_back({DiagnosticSeverity::Error, "growth_cost_increased",
                                      "incremental adjustment did not preserve its weighted objective"});
        return output;
    }
    if (!solved.usable())
    {
        output.status = solved.status == plabundle::SolveStatus::InvalidInput ? Status::InvalidInput :
                        solved.status == plabundle::SolveStatus::UnsupportedConfiguration
                            ? Status::UnsupportedCameraModel
                            : solved.status == plabundle::SolveStatus::Cancelled ? Status::Cancelled : Status::Failed;
        if (solved.qualityGateRejected)
        {
            output.rejection = BundleRejection{
                solved.quality.meanRmsBefore, solved.quality.meanRmsAfter,
                solved.quality.optimizedTracks, solved.quality.totalTracks,
                0, std::nullopt, solved.qualityGateMessage};
            output.diagnostics.push_back({DiagnosticSeverity::Error, "bundle_quality_rejected",
                solved.qualityGateMessage + " mean_track_rms_before=" + std::to_string(solved.quality.meanRmsBefore) +
                " mean_track_rms_after=" + std::to_string(solved.quality.meanRmsAfter) +
                " active=" + std::to_string(solved.quality.optimizedTracks) + "/" +
                std::to_string(solved.quality.totalTracks)});
        }
        output.diagnostics.push_back({DiagnosticSeverity::Error,
                                      "frame_bundle_failed",
                                      (solved.backendMessage.empty() ? "PlaBundle did not produce a usable solution"
                                                                      : solved.backendMessage)});
        return output;
    }

    output.status = Status::Success;
    if (options.adaptiveCalibrationMask)
        output.committedCalibrationMask = solved.quality.referenceCommittedIntrinsicParameterMask;
    else
        for (std::size_t i = 0; i < output.committedCalibrationMask.size(); ++i)
            output.committedCalibrationMask[i] = plabundle::sharedIntrinsicParameterEnabled(
                solverOptions, static_cast<plabundle::IntrinsicParameter>(i));
    output.cameras = solved.refinedCameras.empty() ? std::move(cameras) : solved.refinedCameras;
    for (const auto id : output.calibrationGroupIds)
        output.committedGroupMasks.try_emplace(id, output.committedCalibrationMask);
    if (selectedMask)
    {
        for (std::size_t i = 0; i < output.cameras.size(); ++i)
        {
            const auto& mask = output.committedGroupMasks.at(images[i].calibrationGroupId);
            const auto original = placamera::FramePinholeNumericState::fromModel(
                dynamic_cast<const placamera::FramePinholeModel&>(*images[i].camera));
            auto& state = output.cameras[i];
            const auto& previous = original.intrinsics();
            auto updated = state.intrinsics();
            if (!mask[0] && !mask[1] && updated.focalY != previous.focalY)
            {
                // The backend represents aspect by log(fy/fx). Preserve the original
                // pixel value exactly when a masked solve round-trips this ratio.
                updated.focalY = previous.focalY;
                state.setIntrinsics(updated);
            }
            if (!respectsMask(original, state, mask))
            {
                output.status = Status::Failed;
                output.diagnostics.push_back({DiagnosticSeverity::Error, "fixed_intrinsics_changed",
                    "fixed camera calibration changed during BA"});
                return output;
            }
        }
    }
    output.points.reserve(solved.points.size());
    for (std::size_t index = 0; index < solved.points.size() && index < trackIds.size(); ++index)
    {
        const plabundle::RefinedPoint& point = solved.points[index];
        if (!point.valid || !finitePoint(point.point))
        {
            continue;
        }
        output.points.push_back(PointResult{
            trackIds[index],
            placamera::GroundCoordinate{output.cameras.front().groundFrame(), point.point},
            index < trackObservationIds.size() ? trackObservationIds[index] : std::vector<EntityId>{}});
    }
    if (!trackIndices.empty())
    {
        std::unordered_set<EntityId> kept;
        for (const auto& p : output.points)
            kept.insert(p.id);
        const auto missing = [&](const auto id) { return !kept.contains(id); };
        if (std::any_of(fixedTrackIds.begin(), fixedTrackIds.end(), missing) ||
            std::any_of(options.pointConstraints.begin(), options.pointConstraints.end(),
                        [&](const auto& c) { return missing(c.trackId); }) ||
            std::any_of(options.scaleBars.begin(), options.scaleBars.end(),
                        [&](const auto& b) { return missing(b.firstTrackId) || missing(b.secondTrackId); }))
        {
            output.status = Status::Failed;
            output.diagnostics.push_back({DiagnosticSeverity::Error, "constrained_track_lost",
                                          "a constrained point failed bundle validation"});
            return output;
        }
    }
    output.diagnostics.push_back({DiagnosticSeverity::Info,
                                  "frame_bundle_solved",
                                  "frame bundle adjustment solved by plabundle"});
    return output;
}

} // namespace plasfm::bundle
