#include "plasfm/sfm.hpp"
#include "plasfm/bundle/frame_bundle.hpp"
#include "plasfm/components/component_graph.hpp"
#include "plasfm/geometry/camera_geometry.hpp"
#include "plasfm/initialization/initial_pair.hpp"
#include "plasfm/initialization/initial_pair_trial.hpp"
#include "plasfm/initialization/two_view_initialize.hpp"
#include "plasfm/registration/incremental.hpp"
#include "plasfm/tracks/track_graph.hpp"

#include <placamera/frame_camera.h>

#include <algorithm>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace plasfm
{

namespace
{

void addDiagnostic(std::vector<Diagnostic>* diagnostics,
                   DiagnosticSeverity severity,
                   const char* code,
                   const char* message)
{
    if (diagnostics != nullptr)
    {
        diagnostics->push_back(Diagnostic{severity, code, message});
    }
}

void publishDiagnostic(const Diagnostic& diagnostic, const Callbacks& callbacks)
{
    if (callbacks.onDiagnostic)
    {
        callbacks.onDiagnostic(diagnostic.severity, diagnostic.message);
    }
}

void publishTracks(const std::vector<TrackInput>& tracks, Result& result)
{
    result.tracks.reserve(tracks.size());
    for (const TrackInput& track : tracks)
    {
        TrackResult published;
        published.id = track.id;
        published.observationIds.reserve(track.observations.size());
        for (const Observation& observation : track.observations)
        {
            published.observationIds.push_back(observation.id);
        }
        result.tracks.push_back(std::move(published));
    }
}

std::vector<PointResult> triangulatePointResults(
    const std::vector<TrackInput>& tracks,
    const Problem& problem,
    const std::unordered_set<EntityId>* activeImageIds)
{
    std::unordered_map<EntityId, const ImageInput*> imagesById;
    imagesById.reserve(problem.images.size());
    for (const ImageInput& image : problem.images)
    {
        imagesById.emplace(image.id, &image);
    }

    std::vector<PointResult> points;
    points.reserve(tracks.size());
    for (const TrackInput& track : tracks)
    {
        bool published = false;
        for (std::size_t first = 0; first < track.observations.size() && !published; ++first)
        {
            for (std::size_t second = first + 1; second < track.observations.size(); ++second)
            {
                const Observation& firstObservation = track.observations[first];
                const Observation& secondObservation = track.observations[second];
                if (firstObservation.imageId == secondObservation.imageId)
                {
                    continue;
                }
                if (activeImageIds != nullptr &&
                    (!activeImageIds->contains(firstObservation.imageId) ||
                     !activeImageIds->contains(secondObservation.imageId)))
                {
                    continue;
                }
                const auto firstImage = imagesById.find(firstObservation.imageId);
                const auto secondImage = imagesById.find(secondObservation.imageId);
                if (firstImage == imagesById.end() || secondImage == imagesById.end())
                {
                    continue;
                }
                const geometry::TriangulationResult triangulation = geometry::triangulatePair(
                    *firstImage->second->camera, firstObservation.pixel,
                    *secondImage->second->camera, secondObservation.pixel);
                if (!triangulation.succeeded())
                {
                    continue;
                }

                PointResult point{track.id, triangulation.value->point, {}};
                point.observationIds.reserve(track.observations.size());
                for (const Observation& observation : track.observations)
                {
                    point.observationIds.push_back(observation.id);
                }
                points.push_back(std::move(point));
                published = true;
            }
        }
    }
    return points;
}

void publishTriangulatedPoints(const std::vector<TrackInput>& tracks,
                               const Problem& problem,
                               Result& result,
                               const Callbacks& callbacks,
                               const std::unordered_set<EntityId>* activeImageIds = nullptr)
{
    result.points = triangulatePointResults(tracks, problem, activeImageIds);
    std::unordered_set<EntityId> publishedIds;
    publishedIds.reserve(result.points.size());
    for (const PointResult& point : result.points)
    {
        publishedIds.insert(point.id);
    }
    for (const TrackInput& track : tracks)
    {
        // When an active camera subset is supplied, tracks that only touch
        // unregistered cameras are expected to wait for a later registration
        // round. Keep diagnostics for the final/full publication only.
        if (activeImageIds == nullptr && !publishedIds.contains(track.id))
        {
            const Diagnostic diagnostic{DiagnosticSeverity::Warning,
                                        "track_triangulation_unavailable",
                                        "track has no supported, successfully triangulated observation pair"};
            result.diagnostics.push_back(diagnostic);
            publishDiagnostic(diagnostic, callbacks);
        }
    }
}

void publishComponents(const std::vector<TrackInput>& tracks,
                       const Problem& problem,
                       Result& result)
{
    const components::GraphResult graph = components::buildImageComponents(problem.images, tracks);
    result.components = graph.components;

    std::unordered_map<EntityId, EntityId> observationImages;
    for (const TrackInput& track : tracks)
    {
        for (const Observation& observation : track.observations)
        {
            observationImages.emplace(observation.id, observation.imageId);
        }
    }
    for (const PointResult& point : result.points)
    {
        if (point.observationIds.empty())
        {
            continue;
        }
        const auto image = observationImages.find(point.observationIds.front());
        if (image == observationImages.end())
        {
            continue;
        }
        const auto componentId = graph.imageToComponent.find(image->second);
        if (componentId == graph.imageToComponent.end())
        {
            continue;
        }
        const auto component = std::find_if(result.components.begin(), result.components.end(),
                                            [&](const ComponentResult& value) {
                                                return value.id == componentId->second;
                                            });
        if (component != result.components.end())
        {
            component->pointIds.push_back(point.id);
        }
    }
    for (ComponentResult& component : result.components)
    {
        std::sort(component.pointIds.begin(), component.pointIds.end());
    }
}

std::shared_ptr<const placamera::RasterModel> reposedCamera(const ImageInput& image,
                                                             const placamera::Pose& pose)
{
    const auto* frame = dynamic_cast<const placamera::FramePinholeModel*>(image.camera.get());
    if (frame == nullptr)
    {
        return image.camera;
    }
    return std::make_shared<placamera::FramePinholeModel>(frame->withPose(frame->instanceId(), pose));
}

Problem initializedProblem(const Problem& problem, const initialization::TwoViewResult& initialization)
{
    Problem result = problem;
    for (ImageInput& image : result.images)
    {
        if (initialization.firstPose && image.id == initialization.firstImageId)
        {
            image.camera = reposedCamera(image, *initialization.firstPose);
        }
        else if (initialization.secondPose && image.id == initialization.secondImageId)
        {
            image.camera = reposedCamera(image, *initialization.secondPose);
        }
    }
    return result;
}

void publishCameras(const Problem& problem,
                    Result& result,
                    const std::optional<initialization::TwoViewResult>& initialization,
                    const std::unordered_set<EntityId>* registeredImageIds)
{
    result.cameras.reserve(problem.images.size());
    for (const ImageInput& image : problem.images)
    {
        CameraResult camera;
        camera.imageId = image.id;
        camera.model = image.camera;
        camera.registered = registeredImageIds != nullptr && registeredImageIds->contains(image.id);
        if (const auto* frame = dynamic_cast<const placamera::FramePinholeModel*>(image.camera.get()))
        {
            camera.pose = frame->pose();
        }
        if (!camera.pose && initialization && initialization->succeeded())
        {
            if (image.id == initialization->firstImageId)
            {
                camera.pose = initialization->firstPose;
            }
            else if (image.id == initialization->secondImageId)
            {
                camera.pose = initialization->secondPose;
            }
        }
        result.cameras.push_back(std::move(camera));
    }
}

std::vector<Problem> partitionComponentProblems(const Problem& problem,
                                                const std::vector<TrackInput>& tracks,
                                                const components::GraphResult& graph)
{
    std::vector<Problem> partitions;
    partitions.reserve(graph.components.size());
    for (const ComponentResult& component : graph.components)
    {
        std::unordered_set<EntityId> componentImages(component.imageIds.begin(), component.imageIds.end());
        Problem local;
        for (const ImageInput& image : problem.images)
        {
            if (componentImages.contains(image.id))
            {
                local.images.push_back(image);
            }
        }
        if (!problem.tracks.empty())
        {
            for (const TrackInput& track : tracks)
            {
                const auto owner = graph.trackToComponent.find(track.id);
                if (owner != graph.trackToComponent.end() && owner->second == component.id)
                {
                    local.tracks.push_back(track);
                }
            }
        }
        else
        {
            for (const Observation& observation : problem.observations)
            {
                if (componentImages.contains(observation.imageId))
                {
                    local.observations.push_back(observation);
                }
            }
            for (const VerifiedPair& pair : problem.verifiedPairs)
            {
                const auto first = graph.imageToComponent.find(pair.firstImageId);
                const auto second = graph.imageToComponent.find(pair.secondImageId);
                if (first != graph.imageToComponent.end() && second != graph.imageToComponent.end() &&
                    first->second == component.id && second->second == component.id)
                {
                    local.verifiedPairs.push_back(pair);
                }
            }
        }
        partitions.push_back(std::move(local));
    }
    return partitions;
}

Result runIndependentComponents(const Problem& problem,
                                const std::vector<TrackInput>& tracks,
                                const components::GraphResult& graph,
                                const Options& options,
                                const Callbacks& callbacks)
{
    Result aggregate;
    const std::vector<Problem> partitions = partitionComponentProblems(problem, tracks, graph);
    bool allSucceeded = true;
    for (const Problem& partition : partitions)
    {
        const Result local = run(partition, options, callbacks);
        aggregate.cameras.insert(aggregate.cameras.end(), local.cameras.begin(), local.cameras.end());
        aggregate.points.insert(aggregate.points.end(), local.points.begin(), local.points.end());
        aggregate.tracks.insert(aggregate.tracks.end(), local.tracks.begin(), local.tracks.end());
        aggregate.components.insert(aggregate.components.end(), local.components.begin(), local.components.end());
        aggregate.diagnostics.insert(aggregate.diagnostics.end(), local.diagnostics.begin(), local.diagnostics.end());
        allSucceeded = allSucceeded && local.status == Status::Success;
        if (local.status == Status::Cancelled)
        {
            aggregate.status = Status::Cancelled;
            return aggregate;
        }
    }

    const Diagnostic pending{DiagnosticSeverity::Info,
                             "component_merge_pending",
                             problem.componentTies.empty()
                                 ? "independent components were reconstructed but still use separate Sim(3) gauges"
                                 : "component ties were accepted but Sim(3) component merge is not enabled yet"};
    aggregate.diagnostics.push_back(pending);
    publishDiagnostic(pending, callbacks);
    aggregate.status = allSucceeded ? Status::NotImplemented : Status::Failed;
    return aggregate;
}

void refineInitialPairWithBundle(const Problem& problem,
                                 const std::vector<TrackInput>& tracks,
                                 const Options& options,
                                 Problem& geometryProblem,
                                 Result& result)
{
    if (result.initialPairId == std::nullopt || problem.verifiedPairs.empty())
    {
        return;
    }
    const auto pair = std::find_if(problem.verifiedPairs.begin(), problem.verifiedPairs.end(),
                                   [&](const VerifiedPair& candidate) {
                                       return candidate.id == *result.initialPairId;
                                   });
    if (pair == problem.verifiedPairs.end())
    {
        return;
    }

    std::vector<ImageInput> pairImages;
    const auto appendPairImage = [&](EntityId imageId) {
        const auto image = std::find_if(geometryProblem.images.begin(), geometryProblem.images.end(),
                                        [&](const ImageInput& candidate) { return candidate.id == imageId; });
        if (image != geometryProblem.images.end())
        {
            pairImages.push_back(*image);
        }
    };
    appendPairImage(pair->firstImageId);
    appendPairImage(pair->secondImageId);
    if (pairImages.size() != 2)
    {
        return;
    }

    std::vector<TrackInput> pairTracks;
    pairTracks.reserve(tracks.size());
    for (const TrackInput& track : tracks)
    {
        TrackInput filtered;
        filtered.id = track.id;
        for (const Observation& observation : track.observations)
        {
            if (observation.imageId == pair->firstImageId || observation.imageId == pair->secondImageId)
            {
                filtered.observations.push_back(observation);
            }
        }
        if (filtered.observations.size() >= 2)
        {
            pairTracks.push_back(std::move(filtered));
        }
    }

    bundle::FrameBundleOptions bundleOptions;
    bundleOptions.threadCount = static_cast<int>(std::max<std::size_t>(1, options.threadCount));
    bundleOptions.maxIterations = std::max(1, options.bundleMaxIterations);
    bundleOptions.refineCameraPose = options.refineCameraPose;
    bundleOptions.refineSharedIntrinsics = options.refineSharedIntrinsics;
    bundleOptions.enablePointFilter = options.enableBundlePointFilter;
    const bundle::FrameBundleResult bundleResult =
        bundle::solveFrameBundle(pairImages, pairTracks, bundleOptions);
    if (!bundleResult.succeeded())
    {
        result.diagnostics.insert(result.diagnostics.end(),
                                  bundleResult.diagnostics.begin(), bundleResult.diagnostics.end());
        return;
    }

    for (std::size_t index = 0; index < pairImages.size() && index < bundleResult.cameras.size(); ++index)
    {
        for (ImageInput& image : geometryProblem.images)
        {
            if (image.id != pairImages[index].id)
            {
                continue;
            }
            const auto* frame = dynamic_cast<const placamera::FramePinholeModel*>(image.camera.get());
            if (frame != nullptr)
            {
                image.camera = std::make_shared<const placamera::FramePinholeModel>(
                    frame->withPose(frame->instanceId(), bundleResult.cameras[index].pose()));
            }
        }
    }
    result.diagnostics.insert(result.diagnostics.end(),
                              bundleResult.diagnostics.begin(), bundleResult.diagnostics.end());
}

bool refineRegisteredBundle(const std::vector<EntityId>& registeredOrder,
                            const std::vector<TrackInput>& tracks,
                            const Options& options,
                            Problem& geometryProblem,
                            Result& result)
{
    if (registeredOrder.size() < 2)
    {
        return false;
    }
    std::unordered_set<EntityId> registered(registeredOrder.begin(), registeredOrder.end());
    std::vector<ImageInput> images;
    images.reserve(registeredOrder.size());
    for (const EntityId imageId : registeredOrder)
    {
        const auto found = std::find_if(geometryProblem.images.begin(), geometryProblem.images.end(),
                                        [&](const ImageInput& image) { return image.id == imageId; });
        if (found == geometryProblem.images.end())
        {
            return false;
        }
        images.push_back(*found);
    }

    std::vector<TrackInput> activeTracks;
    activeTracks.reserve(tracks.size());
    for (const TrackInput& track : tracks)
    {
        TrackInput active;
        active.id = track.id;
        for (const Observation& observation : track.observations)
        {
            if (registered.contains(observation.imageId))
            {
                active.observations.push_back(observation);
            }
        }
        if (active.observations.size() >= 2)
        {
            activeTracks.push_back(std::move(active));
        }
    }

    bundle::FrameBundleOptions bundleOptions;
    bundleOptions.anchorCameraIndex = 0;
    bundleOptions.scaleCameraIndex = 1;
    bundleOptions.threadCount = static_cast<int>(std::max<std::size_t>(1, options.threadCount));
    bundleOptions.maxIterations = std::max(1, options.bundleMaxIterations);
    bundleOptions.refineCameraPose = options.refineCameraPose;
    bundleOptions.refineSharedIntrinsics = options.refineSharedIntrinsics;
    bundleOptions.enablePointFilter = options.enableBundlePointFilter;
    const bundle::FrameBundleResult bundleResult =
        bundle::solveFrameBundle(images, activeTracks, bundleOptions);
    result.diagnostics.insert(result.diagnostics.end(),
                              bundleResult.diagnostics.begin(), bundleResult.diagnostics.end());
    if (!bundleResult.succeeded())
    {
        return false;
    }

    for (std::size_t index = 0; index < images.size() && index < bundleResult.cameras.size(); ++index)
    {
        for (ImageInput& image : geometryProblem.images)
        {
            if (image.id != images[index].id)
            {
                continue;
            }
            const auto* frame = dynamic_cast<const placamera::FramePinholeModel*>(image.camera.get());
            if (frame != nullptr)
            {
                image.camera = std::make_shared<const placamera::FramePinholeModel>(
                    frame->withPose(frame->instanceId(), bundleResult.cameras[index].pose()));
            }
        }
    }
    result.points = bundleResult.points;
    return true;
}

bool registerIncrementalImages(const Problem& problem,
                               const std::vector<TrackInput>& tracks,
                               const Options& options,
                               Problem& geometryProblem,
                               Result& result,
                               const Callbacks& callbacks,
                               std::unordered_set<EntityId>& registeredImageIds)
{
    registeredImageIds.clear();
    if (!result.initialPairId || problem.verifiedPairs.empty() || result.points.empty())
    {
        return false;
    }
    const auto pair = std::find_if(problem.verifiedPairs.begin(), problem.verifiedPairs.end(),
                                   [&](const VerifiedPair& candidate) {
                                       return candidate.id == *result.initialPairId;
                                   });
    if (pair == problem.verifiedPairs.end())
    {
        return false;
    }

    std::vector<EntityId> registeredOrder{pair->firstImageId, pair->secondImageId};
    std::unordered_set<EntityId> registered(registeredOrder.begin(), registeredOrder.end());
    registeredImageIds = registered;
    registration::ResectionOptions resectionOptions;
    resectionOptions.minimumCorrespondences = 6;

    while (true)
    {
        if (callbacks.shouldCancel && callbacks.shouldCancel())
        {
            return true;
        }
        std::unordered_map<EntityId, registration::ResectionResult> estimates;
        std::vector<registration::IncrementalCandidate> candidates;
        for (const ImageInput& image : geometryProblem.images)
        {
            if (registered.contains(image.id))
            {
                continue;
            }
            registration::ResectionResult estimate = registration::registerNextImage(
                image, tracks, result.points, resectionOptions);
            if (!estimate.succeeded())
            {
                continue;
            }
            candidates.push_back({image.id, estimate.acceptedTrackIds.size()});
            estimates.emplace(image.id, std::move(estimate));
        }
        const auto selected = registration::selectNextImage(candidates, registered);
        if (!selected)
        {
            break;
        }
        const std::size_t strongest = selected->support;
        const std::size_t cutoff = strongest <= 99
                                       ? std::max<std::size_t>(2, strongest * 3 / 4)
                                       : std::min<std::size_t>(1000, strongest / 2 + 25);
        if (selected->support < cutoff)
        {
            break;
        }
        const auto estimate = estimates.find(selected->imageId);
        if (estimate == estimates.end() || !estimate->second.pose)
        {
            registered.insert(selected->imageId);
            continue;
        }
        for (ImageInput& image : geometryProblem.images)
        {
            if (image.id != selected->imageId)
            {
                continue;
            }
            const auto* frame = dynamic_cast<const placamera::FramePinholeModel*>(image.camera.get());
            if (frame != nullptr)
            {
                image.camera = std::make_shared<const placamera::FramePinholeModel>(
                    frame->withPose(frame->instanceId(), *estimate->second.pose));
            }
        }
        registered.insert(selected->imageId);
        registeredImageIds = registered;
        registeredOrder.push_back(selected->imageId);
        result.points = triangulatePointResults(tracks, geometryProblem, &registered);
        if (!refineRegisteredBundle(registeredOrder, tracks, options, geometryProblem, result))
        {
            const Diagnostic diagnostic{DiagnosticSeverity::Warning,
                                        "incremental_bundle_skipped",
                                        "incremental frame bundle adjustment did not produce a usable solution"};
            result.diagnostics.push_back(diagnostic);
            publishDiagnostic(diagnostic, callbacks);
        }
        result.diagnostics.push_back({DiagnosticSeverity::Info,
                                      "incremental_camera_registered",
                                      "registered one camera from deterministic 3D/2D resection"});
    }
    if (registered.size() < geometryProblem.images.size())
    {
        const Diagnostic diagnostic{DiagnosticSeverity::Info,
                                    "incremental_registration_incomplete",
                                    "incremental registration stopped before all input images were registered"};
        result.diagnostics.push_back(diagnostic);
        publishDiagnostic(diagnostic, callbacks);
    }
    return false;
}

} // namespace

bool validate(const Problem& problem, std::vector<Diagnostic>* diagnostics)
{
    bool valid = true;
    if (problem.images.empty())
    {
        addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                      "empty_images", "at least one image is required");
        valid = false;
    }

    std::unordered_set<EntityId> imageIds;
    for (const ImageInput& image : problem.images)
    {
        if (image.id == 0 || !imageIds.insert(image.id).second)
        {
            addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                          "invalid_image_id", "image IDs must be non-zero and unique");
            valid = false;
        }
        if (!image.camera)
        {
            addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                          "missing_camera", "every image must provide a PlaCamera model");
            valid = false;
        }
    }

    if (problem.verifiedPairs.empty() && problem.tracks.empty())
    {
        addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                      "missing_observations", "verified pairs or tracks are required");
        valid = false;
    }

    std::unordered_map<EntityId, const Observation*> observationsById;
    std::unordered_map<EntityId, EntityId> observationImageIds;
    observationsById.reserve(problem.observations.size());
    observationImageIds.reserve(problem.observations.size() + problem.tracks.size());
    for (const Observation& observation : problem.observations)
    {
        if (observation.id == 0 || !observationsById.emplace(observation.id, &observation).second ||
            observation.imageId == 0 || !imageIds.contains(observation.imageId) ||
            observation.scale <= 0.0)
        {
            addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                          "invalid_observation", "raw observations must have unique IDs, known images and positive scales");
            valid = false;
        }
        observationImageIds.emplace(observation.id, observation.imageId);
    }

    if (!problem.verifiedPairs.empty() && problem.observations.empty())
    {
        addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                      "missing_raw_observations", "verified pairs require the referenced raw observations");
        valid = false;
    }

    if (!problem.verifiedPairs.empty() && !problem.tracks.empty())
    {
        addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                      "ambiguous_observations", "provide verified pairs or pre-built tracks, not both");
        valid = false;
    }

    std::unordered_set<EntityId> verifiedPairIds;
    std::unordered_set<EntityId> verifiedMatchIds;
    for (const VerifiedPair& pair : problem.verifiedPairs)
    {
        if (pair.id == 0 || !verifiedPairIds.insert(pair.id).second ||
            pair.firstImageId == 0 || pair.secondImageId == 0 ||
            pair.firstImageId == pair.secondImageId ||
            !imageIds.contains(pair.firstImageId) || !imageIds.contains(pair.secondImageId))
        {
            addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                          "invalid_verified_pair", "verified pairs must have unique IDs and reference two distinct known images");
            valid = false;
        }
        if (pair.inliers.empty())
        {
            addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                          "empty_verified_pair", "verified pairs must contain at least one inlier");
            valid = false;
        }
        for (const VerifiedMatch& match : pair.inliers)
        {
            if (match.id == 0 || !verifiedMatchIds.insert(match.id).second)
            {
                addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                              "invalid_verified_match", "verified matches must have unique non-zero IDs");
                valid = false;
            }
            const auto first = observationsById.find(match.firstObservationId);
            const auto second = observationsById.find(match.secondObservationId);
            if (first == observationsById.end() || second == observationsById.end() ||
                first->second->imageId != pair.firstImageId ||
                second->second->imageId != pair.secondImageId)
            {
                addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                              "invalid_verified_match", "verified matches must reference observations from their ordered image pair");
                valid = false;
            }
        }
    }

    std::unordered_set<EntityId> trackIds;
    std::unordered_set<EntityId> observationIds;
    for (const TrackInput& track : problem.tracks)
    {
        if (track.id == 0 || !trackIds.insert(track.id).second || track.observations.empty())
        {
            addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                          "invalid_track", "tracks must have unique non-zero IDs and observations");
            valid = false;
        }
        for (const Observation& observation : track.observations)
        {
            observationImageIds.emplace(observation.id, observation.imageId);
            if (observation.id == 0 || !observationIds.insert(observation.id).second ||
                observation.imageId == 0 || !imageIds.contains(observation.imageId) ||
                observation.trackId != track.id || observation.scale <= 0.0)
            {
                addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                              "invalid_observation", "observations must have unique IDs, known images, owning tracks and positive scales");
                valid = false;
            }
        }
    }

    std::unordered_set<EntityId> componentTieIds;
    for (const ComponentTie& tie : problem.componentTies)
    {
        const auto first = observationImageIds.find(tie.firstObservationId);
        const auto second = observationImageIds.find(tie.secondObservationId);
        if (tie.id == 0 || !componentTieIds.insert(tie.id).second ||
            tie.firstObservationId == 0 || tie.secondObservationId == 0 ||
            tie.firstObservationId == tie.secondObservationId ||
            first == observationImageIds.end() || second == observationImageIds.end() ||
            first->second == second->second)
        {
            addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                          "invalid_component_tie",
                          "component ties must reference two distinct observations from different images");
            valid = false;
        }
    }

    return valid;
}

Result run(const Problem& problem, const Options& options, const Callbacks& callbacks)
{
    Result result;
    callbacks.onProgress ? callbacks.onProgress(Stage::Validation, 0.0) : void();
    if (!validate(problem, &result.diagnostics))
    {
        result.status = Status::InvalidInput;
        for (const Diagnostic& diagnostic : result.diagnostics)
        {
            publishDiagnostic(diagnostic, callbacks);
        }
        return result;
    }

    if (callbacks.shouldCancel && callbacks.shouldCancel())
    {
        result.status = Status::Cancelled;
        return result;
    }

    if (callbacks.onProgress)
    {
        callbacks.onProgress(Stage::TrackConstruction, 0.0);
    }

    std::vector<TrackInput> tracks;
    if (!problem.tracks.empty())
    {
        tracks = problem.tracks;
    }
    else
    {
        TrackGraphResult graph = buildTrackGraph(problem.observations, problem.verifiedPairs);
        result.diagnostics.insert(result.diagnostics.end(), graph.diagnostics.begin(), graph.diagnostics.end());
        for (const Diagnostic& diagnostic : graph.diagnostics)
        {
            publishDiagnostic(diagnostic, callbacks);
        }
        if (!graph.succeeded())
        {
            result.status = Status::Failed;
            return result;
        }
        tracks = std::move(graph.tracks);
    }

    const components::GraphResult imageComponents =
        components::buildImageComponents(problem.images, tracks);
    if (imageComponents.components.size() > 1)
    {
        return runIndependentComponents(problem, tracks, imageComponents, options, callbacks);
    }

    std::optional<initialization::TwoViewResult> twoViewInitialization;
    Problem geometryProblem = problem;
    if (callbacks.onProgress)
    {
        callbacks.onProgress(Stage::Initialization, 0.0);
    }
    if (const auto bestTrial = initialization::selectBestInitialPairTrial(problem, tracks, options))
    {
        result.initialPairId = bestTrial->candidate.pairId;
        twoViewInitialization = bestTrial->initialization;
        geometryProblem = initializedProblem(problem, *twoViewInitialization);
        result.diagnostics.push_back({DiagnosticSeverity::Info,
                                      "initial_pair_trial_selected",
                                      "selected the deterministic initial pair after initialization, triangulation and BA scoring"});
        publishDiagnostic(result.diagnostics.back(), callbacks);
    }
    else if (const auto initialPair = initialization::selectInitialPair(problem.verifiedPairs))
    {
        result.initialPairId = initialPair->pairId;
        twoViewInitialization = initialization::initializeTwoView(problem, *initialPair);
        if (twoViewInitialization->succeeded())
        {
            geometryProblem = initializedProblem(problem, *twoViewInitialization);
            result.diagnostics.push_back({DiagnosticSeverity::Info,
                                          "two_view_initialized",
                                          "deterministic two-view pose initialized from the selected pair"});
        }
        else
        {
            result.diagnostics.push_back({DiagnosticSeverity::Warning,
                                          "two_view_initialization_pending",
                                          twoViewInitialization->message});
        }
        publishDiagnostic(result.diagnostics.back(), callbacks);
    }

    if (callbacks.onProgress)
    {
        callbacks.onProgress(Stage::Initialization, 1.0);
    }

    publishTracks(tracks, result);
    std::unordered_set<EntityId> initialRegisteredImages;
    if (twoViewInitialization && twoViewInitialization->succeeded())
    {
        initialRegisteredImages.insert(twoViewInitialization->firstImageId);
        initialRegisteredImages.insert(twoViewInitialization->secondImageId);
    }
    const std::unordered_set<EntityId>* activeImages =
        initialRegisteredImages.empty() ? nullptr : &initialRegisteredImages;
    publishTriangulatedPoints(tracks, geometryProblem, result, callbacks, activeImages);
    publishComponents(tracks, geometryProblem, result);
    if (callbacks.onProgress)
    {
        callbacks.onProgress(Stage::TrackConstruction, 1.0);
    }

    if (callbacks.shouldCancel && callbacks.shouldCancel())
    {
        result.status = Status::Cancelled;
        return result;
    }

    if (callbacks.onProgress)
    {
        callbacks.onProgress(Stage::BundleAdjustment, 0.0);
    }
    std::vector<EntityId> registeredOrder;
    if (twoViewInitialization && twoViewInitialization->succeeded())
    {
        registeredOrder = {twoViewInitialization->firstImageId, twoViewInitialization->secondImageId};
        // Keep the established two-view BA assembly for the bootstrap stage;
        // the multi-camera bundle path is only entered after a new camera has
        // been registered and the active point set has been refreshed.
        refineInitialPairWithBundle(problem, tracks, options, geometryProblem, result);
        result.points = triangulatePointResults(tracks, geometryProblem, &initialRegisteredImages);
    }
    if (callbacks.onProgress)
    {
        callbacks.onProgress(Stage::BundleAdjustment, 1.0);
        callbacks.onProgress(Stage::Registration, 0.0);
    }
    const bool registrationCancelled =
    registerIncrementalImages(problem, tracks, options, geometryProblem, result, callbacks,
                              initialRegisteredImages);
    if (registrationCancelled)
    {
        result.components.clear();
        publishComponents(tracks, geometryProblem, result);
        publishCameras(geometryProblem, result, twoViewInitialization, &initialRegisteredImages);
        result.status = Status::Cancelled;
        result.diagnostics.push_back({DiagnosticSeverity::Info,
                                      "sfm_cancelled",
                                      "SfM cancelled during incremental registration"});
        return result;
    }
    if (callbacks.onProgress)
    {
        callbacks.onProgress(Stage::Registration, 1.0);
    }
    result.components.clear();
    publishComponents(tracks, geometryProblem, result);
    publishCameras(geometryProblem, result, twoViewInitialization, &initialRegisteredImages);
    const bool hasError = std::any_of(result.diagnostics.begin(), result.diagnostics.end(),
                                      [](const Diagnostic& diagnostic) {
                                          return diagnostic.severity == DiagnosticSeverity::Error;
                                      });
    const bool fullyRegistered = !problem.images.empty() &&
                                 initialRegisteredImages.size() == problem.images.size() &&
                                 !result.points.empty() && !result.components.empty() && !hasError;
    if (fullyRegistered)
    {
        result.status = Status::Success;
        result.diagnostics.push_back({DiagnosticSeverity::Info,
                                      "sfm_completed",
                                      "SfM reconstruction completed for all input images"});
    }
    else
    {
        result.status = Status::NotImplemented;
        result.diagnostics.push_back({DiagnosticSeverity::Info,
                                      "pipeline_incomplete",
                                      "SfM reconstruction returned a partial result"});
    }
    return result;
}

} // namespace plasfm
