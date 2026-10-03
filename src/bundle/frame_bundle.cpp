#include "plasfm/bundle/frame_bundle.hpp"

#include <plabundle/solver.h>

#include <algorithm>
#include <cmath>
#include <limits>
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

FrameBundleResult solveFrameBundle(const std::vector<ImageInput>& images,
                                   const std::vector<TrackInput>& tracks,
                                   const FrameBundleOptions& options)
{
    FrameBundleResult output;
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
    problem.fixedCameraIndices.push_back(static_cast<int>(options.anchorCameraIndex));
    if (options.scaleCameraIndex != options.anchorCameraIndex)
    {
        problem.fixedCameraIndices.push_back(static_cast<int>(options.scaleCameraIndex));
    }
    problem.gauge.policy = plabundle::GaugePolicy::RequireExplicitGauge;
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

    std::vector<EntityId> trackIds;
    std::vector<std::vector<EntityId>> trackObservationIds;
    trackIds.reserve(tracks.size());
    trackObservationIds.reserve(tracks.size());
    for (const TrackInput& track : tracks)
    {
        if (track.observations.size() < 2)
        {
            continue;
        }

        std::optional<std::array<double, 3>> initialPoint;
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
        problem.tracks.push_back(std::move(bundleTrack));
        trackIds.push_back(track.id);
        std::vector<EntityId> observationIds;
        observationIds.reserve(track.observations.size());
        for (const Observation& observation : track.observations)
        {
            observationIds.push_back(observation.id);
        }
        trackObservationIds.push_back(std::move(observationIds));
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
    solverOptions.calibration.refineCameraPose = options.refineCameraPose;
    solverOptions.calibration.refineSharedFocalLength = options.refineSharedIntrinsics;
    solverOptions.solver.maxIterations = std::max(1, options.maxIterations);
    solverOptions.solver.numThreads = std::max(1, options.threadCount);
    solverOptions.solver.enablePointFilter = options.enablePointFilter;
    solverOptions.solver.logIterationProgress = false;

    const plabundle::Result solved = plabundle::Solver().solve(problem, solverOptions);
    output.initialCost = solved.plaMatrix.initialCost;
    output.finalCost = solved.plaMatrix.finalCost;
    if (!solved.usable())
    {
        output.status = solved.status == plabundle::SolveStatus::UnsupportedConfiguration
                            ? Status::UnsupportedCameraModel
                            : solved.status == plabundle::SolveStatus::Cancelled ? Status::Cancelled : Status::Failed;
        output.diagnostics.push_back({DiagnosticSeverity::Error,
                                      "frame_bundle_failed",
                                      (solved.backendMessage.empty() ? "PlaBundle did not produce a usable solution"
                                                                      : solved.backendMessage)});
        return output;
    }

    output.status = Status::Success;
    output.cameras = solved.refinedCameras.empty() ? std::move(cameras) : solved.refinedCameras;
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
    output.diagnostics.push_back({DiagnosticSeverity::Info,
                                  "frame_bundle_solved",
                                  "frame bundle adjustment solved by plabundle"});
    return output;
}

} // namespace plasfm::bundle
