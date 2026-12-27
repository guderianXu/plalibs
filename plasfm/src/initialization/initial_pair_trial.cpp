#include "plasfm/initialization/initial_pair_trial.hpp"
#include "../work.hpp"
#include "../registration/next_pose.hpp"
#include "../bundle/policy.hpp"
#include "plasfm/geometry/camera_geometry.hpp"

#include <plamatrix/plamatrix.h>
#include <placamera/frame_camera.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <unordered_map>

namespace plasfm::initialization
{

namespace
{

std::shared_ptr<const placamera::RasterModel> reposedCamera(const ImageInput& image,
                                                             const placamera::Pose& pose)
{
    const auto* frame = dynamic_cast<const placamera::FramePinholeModel*>(image.camera.get());
    if (frame == nullptr)
    {
        return image.camera;
    }
    return std::make_shared<const placamera::FramePinholeModel>(frame->withPose(frame->instanceId(), pose));
}

std::vector<ImageInput> pairImages(const Problem& problem, const InitialPairCandidate& candidate)
{
    std::vector<ImageInput> images;
    const auto append = [&](EntityId id) {
        const auto found = std::find_if(problem.images.begin(), problem.images.end(),
                                        [&](const ImageInput& image) { return image.id == id; });
        if (found != problem.images.end())
        {
            images.push_back(*found);
        }
    };
    append(candidate.firstImageId);
    append(candidate.secondImageId);
    return images;
}

std::vector<TrackInput> pairTracks(const std::vector<TrackInput>& tracks,
                                   const InitialPairCandidate& candidate)
{
    std::vector<TrackInput> filtered;
    filtered.reserve(tracks.size());
    for (const TrackInput& track : tracks)
    {
        TrackInput pairTrack;
        pairTrack.id = track.id;
        for (const Observation& observation : track.observations)
        {
            if (observation.imageId == candidate.firstImageId || observation.imageId == candidate.secondImageId)
            {
                pairTrack.observations.push_back(observation);
            }
        }
        if (pairTrack.observations.size() >= 2)
        {
            filtered.push_back(std::move(pairTrack));
        }
    }
    return filtered;
}

double scoreReprojectionError(const std::vector<ImageInput>& images,
                              const std::vector<TrackInput>& tracks,
                              const bundle::FrameBundleResult& bundleResult)
{
    if (images.size() != 2)
    {
        return std::numeric_limits<double>::infinity();
    }
    std::unordered_map<EntityId, const PointResult*> points;
    for (const PointResult& point : bundleResult.points)
    {
        points.emplace(point.id, &point);
    }
    std::array<double, 2> squared{{0.0, 0.0}};
    std::array<std::size_t, 2> counts{{0, 0}};
    for (const TrackInput& track : tracks)
    {
        const auto point = points.find(track.id);
        if (point == points.end())
        {
            continue;
        }
        for (const Observation& observation : track.observations)
        {
            std::size_t cameraIndex = 2;
            if (observation.imageId == images[0].id)
            {
                cameraIndex = 0;
            }
            else if (observation.imageId == images[1].id)
            {
                cameraIndex = 1;
            }
            if (cameraIndex >= 2 || cameraIndex >= bundleResult.cameras.size())
            {
                continue;
            }
            const auto projection = bundleResult.cameras[cameraIndex].groundToImage(point->second->position);
            if (!projection)
            {
                continue;
            }
            const double ds = projection.value().image.sample - observation.pixel.sample;
            const double dl = projection.value().image.line - observation.pixel.line;
            const double scale = observation.scale == 0.0 ? 1.0 : observation.scale;
            squared[cameraIndex] += (ds * ds + dl * dl) / (scale * scale);
            ++counts[cameraIndex];
        }
    }
    double maximum = 0.0;
    bool observed = false;
    for (std::size_t index = 0; index < 2; ++index)
    {
        if (counts[index] == 0)
        {
            continue;
        }
        observed = true;
        maximum = std::max(maximum, std::sqrt(squared[index] / static_cast<double>(counts[index])));
    }
    return observed ? maximum : 0.0;
}

double scorePointAccuracy(const std::vector<ImageInput>& images,
                          const std::vector<TrackInput>& tracks,
                          const bundle::FrameBundleResult& bundleResult)
{
    if (images.size() != 2)
    {
        return 0.0;
    }
    std::unordered_map<EntityId, const PointResult*> points;
    for (const PointResult& point : bundleResult.points)
    {
        points.emplace(point.id, &point);
    }
    double total = 0.0;
    std::size_t accepted = 0;
    for (const TrackInput& track : tracks)
    {
        const auto point = points.find(track.id);
        if (point == points.end())
        {
            continue;
        }
        plamatrix::Matrix3d information = plamatrix::Matrix3d::Zero();
        std::size_t observationCount = 0;
        bool usable = true;
        for (const Observation& observation : track.observations)
        {
            std::size_t cameraIndex = 2;
            if (observation.imageId == images[0].id)
            {
                cameraIndex = 0;
            }
            else if (observation.imageId == images[1].id)
            {
                cameraIndex = 1;
            }
            if (cameraIndex >= 2 || cameraIndex >= bundleResult.cameras.size())
            {
                continue;
            }
            const auto& camera = bundleResult.cameras[cameraIndex];
            const auto base = camera.groundToImage(point->second->position);
            if (!base)
            {
                continue;
            }
            std::array<std::array<double, 3>, 2> jacobian{};
            const auto analytic = geometry::projectPointJacobian(camera, point->second->position);
            if (analytic.succeeded())
            {
                jacobian = *analytic.value;
            }
            else
            {
                for (int column = 0; column < 3; ++column)
                {
                    placamera::GroundCoordinate shifted = point->second->position;
                    const double epsilon = 1.0e-6 *
                                           std::max(1.0, std::abs(shifted.position[static_cast<std::size_t>(column)]));
                    shifted.position[static_cast<std::size_t>(column)] += epsilon;
                    const auto projected = camera.groundToImage(shifted);
                    if (!projected)
                    {
                        continue;
                    }
                    jacobian[0][static_cast<std::size_t>(column)] =
                        (projected.value().image.sample - base.value().image.sample) / epsilon;
                    jacobian[1][static_cast<std::size_t>(column)] =
                        (projected.value().image.line - base.value().image.line) / epsilon;
                }
            }
            double jacobianNormSquared = 0.0;
            for (int row = 0; row < 3; ++row)
            {
                const double first = jacobian[0][static_cast<std::size_t>(row)];
                const double second = jacobian[1][static_cast<std::size_t>(row)];
                jacobianNormSquared += first * first + second * second;
            }
            for (int row = 0; row < 3; ++row)
            {
                for (int column = 0; column < 3; ++column)
                {
                    information(row, column) +=
                        jacobian[0][static_cast<std::size_t>(row)] * jacobian[0][static_cast<std::size_t>(column)] +
                        jacobian[1][static_cast<std::size_t>(row)] * jacobian[1][static_cast<std::size_t>(column)];
                }
            }
            const double pointNorm = std::sqrt(
                point->second->position.position[0] * point->second->position.position[0] +
                point->second->position.position[1] * point->second->position.position[1] +
                point->second->position.position[2] * point->second->position.position[2]);
            const double roundingBound = std::sqrt(jacobianNormSquared) * pointNorm *
                                         static_cast<double>(std::numeric_limits<float>::epsilon());
            const double observationScale = observation.scale == 0.0 ? 1.0 : observation.scale;
            if (!(roundingBound <= observationScale))
            {
                usable = false;
                break;
            }
            ++observationCount;
        }
        if (!usable || observationCount < 2)
        {
            continue;
        }
        const auto decomposition = information.jacobiSvd<plamatrix::ComputeFullU | plamatrix::ComputeFullV>();
        if (decomposition.info() != plamatrix::Success)
        {
            continue;
        }
        const auto& singular = decomposition.singularValues();
        const double norm = std::sqrt(singular(0) * singular(0) +
                                      singular(1) * singular(1) +
                                      singular(2) * singular(2));
        if (!(norm > 0.0) || !std::isfinite(norm))
        {
            continue;
        }
        total += std::min({singular(0), singular(1), singular(2)}) / norm;
        ++accepted;
    }
    return accepted == 0 ? 0.0 : total / static_cast<double>(accepted);
}

} // namespace

InitialPairTrial evaluateInitialPairTrial(const Problem& problem,
                                          const std::vector<TrackInput>& tracks,
                                          const InitialPairCandidate& candidate,
                                          const Options& options,
                                          const PairTrialOptions& settings)
{
    plasfm::detail::WorkTimer timer(&AttemptWork::initialPairs, candidate.inlierCount);
    plasfm::detail::BundlePhase phase(&AttemptWork::trialBundle);
    InitialPairTrial trial;
    trial.candidate = candidate;
    trial.score.firstImageId = candidate.firstImageId;
    trial.score.secondImageId = candidate.secondImageId;
    trial.score.alignedCameraCount = 0;
    const auto images = pairImages(problem, candidate);
    const auto filteredTracks = pairTracks(tracks, candidate);
    trial.initialization = initializeTwoView(problem, candidate, settings);
    if (!trial.initialization.succeeded() || images.size() != 2)
    {
        return trial;
    }

    std::vector<ImageInput> initializedImages = images;
    initializedImages[0].camera = reposedCamera(initializedImages[0], *trial.initialization.firstPose);
    initializedImages[1].camera = reposedCamera(initializedImages[1], *trial.initialization.secondPose);
    bundle::FrameBundleOptions bundleOptions;
    bundleOptions.threadCount = static_cast<int>(std::max<std::size_t>(1, options.threadCount));
    bundleOptions.maxIterations = std::max(1, options.bundleMaxIterations);
    bundleOptions.refineCameraPose = options.refineCameraPose;
    bundle::detail::configureCalibration(bundleOptions, options);
    bundleOptions.enablePointFilter = options.enableBundlePointFilter;
    bundleOptions.refineScaleCameraPose = settings.robustThresholdPixels > 0;
    bundleOptions.callbacks = settings.callbacks;
    trial.bundle = bundle::solveFrameBundle(initializedImages, filteredTracks, bundleOptions);
    if (!trial.bundle.succeeded())
    {
        return trial;
    }

    if (bundleOptions.refineScaleCameraPose && trial.bundle.cameras.size() == 2)
    {
        trial.initialization.firstPose = trial.bundle.cameras[0].pose();
        trial.initialization.secondPose = trial.bundle.cameras[1].pose();
    }
    std::vector<ImageInput> calibrated;
    if (problem.images.size() > 2 && bundle::detail::hasParameters(trial.bundle.committedCalibrationMask))
    {
        calibrated = problem.images;
        if (!bundle::detail::applyCalibration(calibrated, trial.bundle))
        {
            trial.bundle.status = Status::Failed;
            return trial;
        }
    }
    trial.score.alignedCameraCount = 2;
    if (problem.images.size() > 2 &&
        registration::detail::selectNextPose(calibrated.empty() ? problem.images : calibrated,
                                             tracks, trial.bundle.points,
                                             {candidate.firstImageId, candidate.secondImageId}, false, settings.callbacks))
    {
        // Reserve the top score tier for a geometrically verified extension.
        // The speculative pose is not published before incremental BA.
        trial.score.alignedCameraCount = 3;
    }
    trial.score.pointCount = static_cast<std::uint32_t>(trial.bundle.points.size());
    trial.score.pointCountTier = trial.score.pointCount >= 100 ? 1 : 0;
    trial.score.reprojectionError = scoreReprojectionError(initializedImages, filteredTracks, trial.bundle);
    trial.score.accuracy = scorePointAccuracy(initializedImages, filteredTracks, trial.bundle);
    trial.score.accuracyTier = trial.score.accuracy >= 0.0025 ? 1 : 0;
    return trial;
}

std::optional<InitialPairTrial> selectBestInitialPairTrial(const Problem& problem,
                                                           const std::vector<TrackInput>& tracks,
                                                           const Options& options,
                                                           const PairTrialOptions& settings)
{
    std::optional<InitialPairTrial> best;
    std::size_t completed = 0;
    for (const VerifiedPair& pair : problem.verifiedPairs)
    {
        if (!settings.callbacks.report(Stage::Initialization, WorkUnit::CandidatePairs,
                                       completed++, problem.verifiedPairs.size()))
            return std::nullopt;
        const InitialPairCandidate candidate{
            pair.id, pair.firstImageId, pair.secondImageId, pair.inliers.size()};
        InitialPairTrial trial = evaluateInitialPairTrial(problem, tracks, candidate, options, settings);
        if (!trial.succeeded())
        {
            continue;
        }
        if (!best || initialPairScoreBetter(trial.score, best->score))
        {
            best = std::move(trial);
        }
    }
    settings.callbacks.report(Stage::Initialization, WorkUnit::CandidatePairs, completed, completed);
    return best;
}

} // namespace plasfm::initialization
