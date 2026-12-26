#include "plasfm/sfm.hpp"
#include "plasfm/bundle/frame_bundle.hpp"
#include "plasfm/components/component_graph.hpp"
#include "plasfm/components/sim3_fit.hpp"
#include "plasfm/geometry/camera_geometry.hpp"
#include "plasfm/initialization/initial_pair.hpp"
#include "plasfm/initialization/initial_pair_trial.hpp"
#include "plasfm/initialization/two_view_initialize.hpp"
#include "registration/next_pose.hpp"
#include "registration/frame_tracks.hpp"
#include "plasfm/tracks/track_graph.hpp"

#include <placamera/frame_camera.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <string>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace plasfm
{

namespace
{

bool validMeasurement(const Observation& obs) noexcept
{
    return std::isfinite(obs.pixel.sample) && std::isfinite(obs.pixel.line) &&
           std::isfinite(obs.scale) && obs.scale > 0.0;
}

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

void publishIncompleteReconstruction(Result& result, bool unsupportedCameraModel, const Callbacks& callbacks)
{
    if (!result.points.empty())
    {
        result.status = Status::PartialSuccess;
        result.diagnostics.push_back({DiagnosticSeverity::Info,
                                      "pipeline_incomplete",
                                      "SfM published usable geometry before the full reconstruction completed"});
    }
    else if (unsupportedCameraModel)
    {
        result.status = Status::UnsupportedCameraModel;
        result.diagnostics.push_back({DiagnosticSeverity::Error,
                                      "unsupported_camera_model",
                                      "SfM could not reconstruct geometry with the supplied camera models"});
    }
    else
    {
        result.status = Status::Failed;
        result.diagnostics.push_back({DiagnosticSeverity::Error,
                                      "reconstruction_unavailable",
                                      "SfM could not reconstruct any points from the supplied observations"});
    }
    publishDiagnostic(result.diagnostics.back(), callbacks);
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

struct TriangulationAttempts
{
    bool supportedPair = false;
    bool unsupportedPair = false;
};

std::vector<PointResult> triangulatePointResults(
    const std::vector<TrackInput>& tracks,
    const Problem& problem,
    const std::unordered_set<EntityId>* activeImageIds,
    TriangulationAttempts* attempts = nullptr)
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
                if (attempts != nullptr)
                {
                    if (triangulation.status == geometry::Status::UnsupportedCameraModel)
                    {
                        attempts->unsupportedPair = true;
                    }
                    else
                    {
                        attempts->supportedPair = true;
                    }
                }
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
                break;
            }
        }
    }
    return points;
}

TriangulationAttempts publishTriangulatedPoints(const std::vector<TrackInput>& tracks,
                                                const Problem& problem,
                                                Result& result,
                                                const Callbacks& callbacks,
                                                const std::unordered_set<EntityId>* activeImageIds)
{
    TriangulationAttempts attempts;
    result.points = triangulatePointResults(tracks, problem, activeImageIds, &attempts);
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
    return attempts;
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

struct ComponentMergeEdge
{
    EntityId targetComponentId = 0;
    EntityId sourceComponentId = 0;
    components::SimilarityTransform sourceToTarget;
};

components::SimilarityTransform composeSimilarity(const components::SimilarityTransform& first,
                                                   const components::SimilarityTransform& second)
{
    components::SimilarityTransform result;
    result.scale = first.scale * second.scale;
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            double value = 0.0;
            for (std::size_t inner = 0; inner < 3; ++inner)
            {
                value += first.rotation[row * 3 + inner] * second.rotation[inner * 3 + column];
            }
            result.rotation[row * 3 + column] = value;
        }
    }
    const auto rotatedTranslation = second.translation;
    for (std::size_t row = 0; row < 3; ++row)
    {
        double value = first.translation[row];
        for (std::size_t column = 0; column < 3; ++column)
        {
            value += first.scale * first.rotation[row * 3 + column] * rotatedTranslation[column];
        }
        result.translation[row] = value;
    }
    return result;
}

components::SimilarityTransform inverseSimilarity(const components::SimilarityTransform& transform)
{
    components::SimilarityTransform result;
    result.scale = 1.0 / transform.scale;
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            result.rotation[row * 3 + column] = transform.rotation[column * 3 + row];
        }
    }
    for (std::size_t row = 0; row < 3; ++row)
    {
        double value = 0.0;
        for (std::size_t column = 0; column < 3; ++column)
        {
            value += result.rotation[row * 3 + column] * transform.translation[column];
        }
        result.translation[row] = -result.scale * value;
    }
    return result;
}

void applySimilarityToCamera(CameraResult& camera,
                             const components::SimilarityTransform& transform)
{
    if (!camera.registered || !camera.pose)
    {
        return;
    }
    const auto newPose = transform.applyPose(*camera.pose, camera.pose->frame);
    camera.pose = newPose;
    const auto* frame = dynamic_cast<const placamera::FramePinholeModel*>(camera.model.get());
    if (frame != nullptr)
    {
        camera.model = std::make_shared<const placamera::FramePinholeModel>(
            frame->withPose(frame->instanceId(), newPose));
    }
}

bool mergeComponentResults(const Problem& problem,
                           const std::vector<TrackInput>& tracks,
                           const components::GraphResult& graph,
                           Result& aggregate,
                           const Callbacks& callbacks)
{
    std::unordered_set<EntityId> registeredComponents;
    for (const CameraResult& camera : aggregate.cameras)
    {
        if (camera.registered)
        {
            registeredComponents.insert(graph.imageToComponent.at(camera.imageId));
        }
    }
    std::unordered_map<EntityId, EntityId> observationComponents;
    for (const TrackInput& track : tracks)
    {
        const auto owner = graph.trackToComponent.find(track.id);
        if (owner == graph.trackToComponent.end())
        {
            continue;
        }
        for (const Observation& observation : track.observations)
        {
            observationComponents.emplace(observation.id, owner->second);
        }
    }
    std::unordered_map<EntityId, const PointResult*> pointsByObservation;
    for (const PointResult& point : aggregate.points)
    {
        for (const EntityId observationId : point.observationIds)
        {
            pointsByObservation.emplace(observationId, &point);
        }
    }

    using ComponentPair = std::pair<EntityId, EntityId>;
    std::map<ComponentPair, std::vector<components::SimilarityCorrespondence>> correspondences;
    std::map<ComponentPair, std::set<std::pair<EntityId, EntityId>>> seenPointPairs;
    for (const ComponentTie& tie : problem.componentTies)
    {
        const auto firstComponent = observationComponents.find(tie.firstObservationId);
        const auto secondComponent = observationComponents.find(tie.secondObservationId);
        const auto firstPoint = pointsByObservation.find(tie.firstObservationId);
        const auto secondPoint = pointsByObservation.find(tie.secondObservationId);
        if (firstComponent == observationComponents.end() || secondComponent == observationComponents.end() ||
            firstPoint == pointsByObservation.end() || secondPoint == pointsByObservation.end() ||
            firstComponent->second == secondComponent->second ||
            !registeredComponents.contains(firstComponent->second) ||
            !registeredComponents.contains(secondComponent->second) ||
            firstPoint->second->position.frame != secondPoint->second->position.frame)
        {
            continue;
        }
        const EntityId target = std::min(firstComponent->second, secondComponent->second);
        const EntityId source = std::max(firstComponent->second, secondComponent->second);
        const PointResult* targetPoint = firstComponent->second == target ? firstPoint->second : secondPoint->second;
        const PointResult* sourcePoint = firstComponent->second == source ? firstPoint->second : secondPoint->second;
        if (!seenPointPairs[{target, source}].insert({targetPoint->id, sourcePoint->id}).second)
        {
            continue;
        }
        correspondences[{target, source}].push_back({tie.id,
                                                      {sourcePoint->position.position[0],
                                                       sourcePoint->position.position[1],
                                                       sourcePoint->position.position[2]},
                                                      {targetPoint->position.position[0],
                                                       targetPoint->position.position[1],
                                                       targetPoint->position.position[2]}});
    }

    std::vector<ComponentMergeEdge> edges;
    for (const auto& [pair, values] : correspondences)
    {
        if (values.size() < 3)
        {
            const Diagnostic diagnostic{DiagnosticSeverity::Warning,
                                        "component_merge_insufficient_ties",
                                        "component merge requires at least three point correspondences"};
            aggregate.diagnostics.push_back(diagnostic);
            publishDiagnostic(diagnostic, callbacks);
            continue;
        }
        const auto fit = components::fitSimilarity(values);
        if (!fit.succeeded)
        {
            const Diagnostic diagnostic{DiagnosticSeverity::Warning,
                                        "component_merge_failed",
                                        fit.message.empty() ? "component Sim(3) fitting failed" : fit.message};
            aggregate.diagnostics.push_back(diagnostic);
            publishDiagnostic(diagnostic, callbacks);
            continue;
        }
        edges.push_back({pair.first, pair.second, fit.transform});
    }
    if (edges.empty())
    {
        return false;
    }

    std::vector<EntityId> componentIds;
    componentIds.reserve(aggregate.components.size());
    for (const ComponentResult& component : aggregate.components)
    {
        componentIds.push_back(component.id);
    }
    std::sort(componentIds.begin(), componentIds.end());
    if (componentIds.empty())
    {
        return false;
    }
    std::unordered_map<EntityId, components::SimilarityTransform> toRoot;
    toRoot.emplace(componentIds.front(), components::SimilarityTransform{});
    bool changed = true;
    while (changed)
    {
        changed = false;
        for (const ComponentMergeEdge& edge : edges)
        {
            const auto target = toRoot.find(edge.targetComponentId);
            const auto source = toRoot.find(edge.sourceComponentId);
            if (target != toRoot.end() && source == toRoot.end())
            {
                toRoot.emplace(edge.sourceComponentId,
                               composeSimilarity(target->second, edge.sourceToTarget));
                changed = true;
            }
            else if (source != toRoot.end() && target == toRoot.end())
            {
                toRoot.emplace(edge.targetComponentId,
                               composeSimilarity(source->second, inverseSimilarity(edge.sourceToTarget)));
                changed = true;
            }
        }
    }

    for (PointResult& point : aggregate.points)
    {
        const auto owner = graph.trackToComponent.find(point.id);
        if (owner == graph.trackToComponent.end())
        {
            continue;
        }
        const auto transform = toRoot.find(owner->second);
        if (transform == toRoot.end())
        {
            continue;
        }
        const std::array<double, 3> position{{point.position.position[0],
                                              point.position.position[1],
                                              point.position.position[2]}};
        const auto transformed = transform->second.apply(position);
        point.position.position = {transformed[0], transformed[1], transformed[2]};
    }
    for (CameraResult& camera : aggregate.cameras)
    {
        const auto owner = graph.imageToComponent.find(camera.imageId);
        if (owner == graph.imageToComponent.end())
        {
            continue;
        }
        const auto transform = toRoot.find(owner->second);
        if (transform != toRoot.end())
        {
            applySimilarityToCamera(camera, transform->second);
        }
    }

    const bool mergedAll = toRoot.size() == componentIds.size();
    if (mergedAll)
    {
        ComponentResult merged;
        merged.id = componentIds.front();
        for (const ComponentResult& component : aggregate.components)
        {
            merged.imageIds.insert(merged.imageIds.end(), component.imageIds.begin(), component.imageIds.end());
            merged.pointIds.insert(merged.pointIds.end(), component.pointIds.begin(), component.pointIds.end());
        }
        std::sort(merged.imageIds.begin(), merged.imageIds.end());
        merged.imageIds.erase(std::unique(merged.imageIds.begin(), merged.imageIds.end()), merged.imageIds.end());
        std::sort(merged.pointIds.begin(), merged.pointIds.end());
        merged.pointIds.erase(std::unique(merged.pointIds.begin(), merged.pointIds.end()), merged.pointIds.end());
        aggregate.components = {std::move(merged)};
        const Diagnostic diagnostic{DiagnosticSeverity::Info,
                                    "component_merged",
                                    "component Sim(3) transforms were applied deterministically"};
        aggregate.diagnostics.push_back(diagnostic);
        publishDiagnostic(diagnostic, callbacks);
    }
    return mergedAll;
}

bool refineMergedBundle(const Problem& problem,
                        const std::vector<TrackInput>& tracks,
                        const components::GraphResult& graph,
                        const Options& options,
                        Result& aggregate)
{
    std::vector<ImageInput> images;
    images.reserve(problem.images.size());
    std::unordered_map<EntityId, const CameraResult*> camerasByImage;
    for (const CameraResult& camera : aggregate.cameras)
    {
        camerasByImage.emplace(camera.imageId, &camera);
    }
    for (const ImageInput& input : problem.images)
    {
        const auto camera = camerasByImage.find(input.id);
        if (camera == camerasByImage.end() || !camera->second->model)
        {
            return false;
        }
        images.push_back({input.id, input.sourceId, camera->second->model});
    }
    if (images.size() < 2)
    {
        return false;
    }

    std::unordered_map<EntityId, std::size_t> imageIndices;
    for (std::size_t index = 0; index < images.size(); ++index)
    {
        imageIndices.emplace(images[index].id, index);
    }
    const auto rootComponent = std::min_element(
        graph.components.begin(), graph.components.end(), [](const ComponentResult& first, const ComponentResult& second) {
            return first.id < second.id;
        });
    if (rootComponent == graph.components.end() || rootComponent->imageIds.size() < 2)
    {
        return false;
    }
    const auto anchor = imageIndices.find(rootComponent->imageIds[0]);
    const auto scale = imageIndices.find(rootComponent->imageIds[1]);
    if (anchor == imageIndices.end() || scale == imageIndices.end())
    {
        return false;
    }

    bundle::FrameBundleOptions bundleOptions;
    bundleOptions.anchorCameraIndex = anchor->second;
    bundleOptions.scaleCameraIndex = scale->second;
    bundleOptions.threadCount = static_cast<int>(std::max<std::size_t>(1, options.threadCount));
    bundleOptions.maxIterations = std::max(1, options.bundleMaxIterations);
    bundleOptions.refineCameraPose = options.refineCameraPose;
    bundleOptions.refineSharedIntrinsics = options.refineSharedIntrinsics;
    bundleOptions.enablePointFilter = options.enableBundlePointFilter;

    std::unordered_set<EntityId> fixedCameraIds;
    for (const ComponentResult& component : graph.components)
    {
        if (component.imageIds.size() >= 2)
        {
            fixedCameraIds.insert(component.imageIds[0]);
            fixedCameraIds.insert(component.imageIds[1]);
        }
    }
    bundleOptions.fixedCameraIds.assign(fixedCameraIds.begin(), fixedCameraIds.end());
    std::sort(bundleOptions.fixedCameraIds.begin(), bundleOptions.fixedCameraIds.end());

    std::unordered_map<EntityId, EntityId> observationToTrack;
    for (const TrackInput& track : tracks)
    {
        for (const Observation& observation : track.observations)
        {
            observationToTrack.emplace(observation.id, track.id);
        }
    }
    for (const PointResult& point : aggregate.points)
    {
        bundleOptions.pointSeeds.push_back(
            {point.id, {point.position.position[0], point.position.position[1], point.position.position[2]}});
    }
    std::unordered_set<EntityId> fixedTrackIds;
    for (const ComponentTie& tie : problem.componentTies)
    {
        const auto firstTrack = observationToTrack.find(tie.firstObservationId);
        const auto secondTrack = observationToTrack.find(tie.secondObservationId);
        if (firstTrack == observationToTrack.end() || secondTrack == observationToTrack.end())
        {
            continue;
        }
        fixedTrackIds.insert(firstTrack->second);
        fixedTrackIds.insert(secondTrack->second);
    }
    bundleOptions.fixedTrackIds.assign(fixedTrackIds.begin(), fixedTrackIds.end());
    std::sort(bundleOptions.fixedTrackIds.begin(), bundleOptions.fixedTrackIds.end());

    const bundle::FrameBundleResult bundleResult =
        bundle::solveFrameBundle(images, tracks, bundleOptions);
    aggregate.diagnostics.insert(aggregate.diagnostics.end(),
                                bundleResult.diagnostics.begin(), bundleResult.diagnostics.end());
    if (!bundleResult.succeeded() || bundleResult.points.empty())
    {
        return false;
    }

    for (std::size_t index = 0; index < images.size() && index < bundleResult.cameras.size(); ++index)
    {
        for (CameraResult& camera : aggregate.cameras)
        {
            if (camera.imageId != images[index].id)
            {
                continue;
            }
            const auto pose = bundleResult.cameras[index].pose();
            camera.pose = pose;
            const auto* frame = dynamic_cast<const placamera::FramePinholeModel*>(camera.model.get());
            if (frame != nullptr)
            {
                camera.model = std::make_shared<const placamera::FramePinholeModel>(
                    frame->withPose(frame->instanceId(), pose));
            }
        }
    }
    aggregate.points = bundleResult.points;
    return true;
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
    bool sawUnsupportedComponent = false;
    bool sawOtherComponent = false;
    for (std::size_t index = 0; index < partitions.size(); ++index)
    {
        const Problem& partition = partitions[index];
        if (partition.verifiedPairs.empty() && partition.tracks.empty())
        {
            // A valid input problem can contain an isolated image with no track.
            publishCameras(partition, aggregate, std::nullopt, nullptr);
            aggregate.components.push_back(graph.components[index]);
            allSucceeded = false;
            continue;
        }
        const Result local = run(partition, options, callbacks);
        aggregate.cameras.insert(aggregate.cameras.end(), local.cameras.begin(), local.cameras.end());
        aggregate.points.insert(aggregate.points.end(), local.points.begin(), local.points.end());
        aggregate.tracks.insert(aggregate.tracks.end(), local.tracks.begin(), local.tracks.end());
        aggregate.components.insert(aggregate.components.end(), local.components.begin(), local.components.end());
        aggregate.diagnostics.insert(aggregate.diagnostics.end(), local.diagnostics.begin(), local.diagnostics.end());
        allSucceeded = allSucceeded && local.succeeded();
        sawUnsupportedComponent = sawUnsupportedComponent || local.status == Status::UnsupportedCameraModel;
        sawOtherComponent = sawOtherComponent || local.status != Status::UnsupportedCameraModel;
        if (local.status == Status::Cancelled)
        {
            aggregate.status = Status::Cancelled;
            return aggregate;
        }
    }

    const bool merged = !problem.componentTies.empty() &&
                        mergeComponentResults(problem, tracks, graph, aggregate, callbacks);
    if (merged)
    {
        const bool bundled = allSucceeded && refineMergedBundle(problem, tracks, graph, options, aggregate);
        const Diagnostic diagnostic{bundled ? DiagnosticSeverity::Info : DiagnosticSeverity::Warning,
                                    bundled ? "global_bundle_solved" : "global_bundle_skipped",
                                    bundled ? "merged components were refined by plabundle"
                                            : "merged components were kept without full global bundle refinement"};
        aggregate.diagnostics.push_back(diagnostic);
        publishDiagnostic(diagnostic, callbacks);
        if (bundled)
        {
            aggregate.status = Status::Success;
            return aggregate;
        }
    }
    else if (!aggregate.points.empty())
    {
        const Diagnostic pending{DiagnosticSeverity::Info,
                                 "component_merge_pending",
                                 problem.componentTies.empty()
                                     ? "the input components have no ties to establish a common Sim(3) gauge"
                                     : "component ties did not produce a complete Sim(3) merge"};
        aggregate.diagnostics.push_back(pending);
        publishDiagnostic(pending, callbacks);
    }
    publishIncompleteReconstruction(aggregate, sawUnsupportedComponent && !sawOtherComponent, callbacks);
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

struct BundleQuality
{
    double rms = std::numeric_limits<double>::infinity();
    std::size_t weakPoints = 0;
};

BundleQuality measureBundle(const bundle::FrameBundleResult& solution,
                            const std::vector<EntityId>& registeredOrder,
                            const std::vector<TrackInput>& tracks)
{
    if (solution.cameras.size() != registeredOrder.size())
        return {};
    std::unordered_map<EntityId, std::size_t> indices;
    for (std::size_t i = 0; i < registeredOrder.size(); ++i)
        indices.emplace(registeredOrder[i], i);
    std::unordered_map<EntityId, const PointResult*> points;
    for (const auto& point : solution.points)
        points.emplace(point.id, &point);
    double squared = 0.0;
    std::size_t count = 0;
    BundleQuality quality;
    // Test the rays to the *adjusted* point. Two noisy measurements can
    // still triangulate even when BA has sent that point to infinity.
    const double parallelLimit = std::cos(0.1 * std::numbers::pi / 180.0);
    std::vector<placamera::Vector3> rays;
    for (const auto& track : tracks)
    {
        const auto point = points.find(track.id);
        if (point == points.end())
            continue;
        bool hasParallax = false;
        rays.clear();
        for (const auto& obs : track.observations)
        {
            const auto& camera = solution.cameras[indices.at(obs.imageId)];
            const auto projected = camera.groundToImage(point->second->position);
            if (!projected)
                return {};
            const double dx = projected.value().image.sample - obs.pixel.sample;
            const double dy = projected.value().image.line - obs.pixel.line;
            squared += dx * dx + dy * dy;
            ++count;
            if (!hasParallax)
            {
                auto ray = point->second->position.position;
                for (std::size_t i = 0; i < 3; ++i)
                    ray[i] -= camera.pose().center[i];
                const double length = std::hypot(ray[0], ray[1], ray[2]);
                if (!(length > 0.0) || !std::isfinite(length))
                    return {};
                for (double& x : ray)
                    x /= length;
                hasParallax = std::any_of(rays.begin(), rays.end(), [&](const auto& other) {
                    return std::abs(std::inner_product(ray.begin(), ray.end(), other.begin(), 0.0)) <
                           parallelLimit;
                });
                rays.push_back(ray);
            }
        }
        if (!hasParallax)
            ++quality.weakPoints;
    }
    if (count > 0)
        quality.rms = std::sqrt(squared / count);
    return quality;
}

void balanceTrackResiduals(std::vector<TrackInput>& tracks)
{
    // Independent feature records can repeat exactly the same measured
    // rays. Keep their identities but count their evidence only once.
    using Measurements = std::vector<std::tuple<EntityId, double, double>>;
    std::map<Measurements, std::vector<TrackInput*>> groups;
    for (auto& track : tracks)
    {
        Measurements key;
        key.reserve(track.observations.size());
        for (const auto& obs : track.observations)
            key.emplace_back(obs.imageId, obs.pixel.sample, obs.pixel.line);
        std::sort(key.begin(), key.end());
        groups[std::move(key)].push_back(&track);
    }
    for (const auto& [measurements, records] : groups)
    {
        // A triangulated point uses three degrees of freedom from 2N
        // coordinates. Weight its remaining residuals as a single track.
        const double dof = 2.0 * static_cast<double>(measurements.size()) - 3.0;
        const double sigma = std::sqrt(dof * static_cast<double>(records.size()));
        for (auto* track : records)
            for (auto& obs : track->observations)
                obs.scale = sigma;
    }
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

    bool usesFeatureScales = false;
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
            usesFeatureScales = usesFeatureScales ||
                std::any_of(active.observations.begin(), active.observations.end(),
                            [](const Observation& obs) { return obs.scale != 1.0; });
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
    bundleOptions.refineScaleCameraPose = images.size() == geometryProblem.images.size();
    // Preserve refined structure across insertions. PlaBundle triangulates
    // just the tracks that have gained a second view this round.
    bundleOptions.pointSeeds.reserve(result.points.size());
    for (const auto& point : result.points)
    {
        bundleOptions.pointSeeds.push_back({point.id, point.position.position});
    }
    auto bundleResult =
        bundle::solveFrameBundle(images, activeTracks, bundleOptions);
    result.diagnostics.insert(result.diagnostics.end(),
                              bundleResult.diagnostics.begin(), bundleResult.diagnostics.end());
    if (!bundleResult.succeeded())
    {
        return false;
    }

    // Feature scales can leave a sparse bridge nearly unconstrained. Retry
    // from the same pre-adjustment poses and points, not the divergent ones.
    // Keep the weighted solve unless both geometry and pixel fit improve.
    if (usesFeatureScales && bundleOptions.refineScaleCameraPose && options.refineCameraPose &&
        !options.refineSharedIntrinsics && bundleResult.cameras.size() == images.size())
    {
        const auto original = measureBundle(bundleResult, registeredOrder, activeTracks);
        if (original.weakPoints > 0)
        {
            balanceTrackResiduals(activeTracks);
            auto retry = bundle::solveFrameBundle(images, activeTracks, bundleOptions);
            if (retry.succeeded() &&
                std::equal(retry.points.begin(), retry.points.end(),
                           bundleResult.points.begin(), bundleResult.points.end(),
                           [](const auto& a, const auto& b) { return a.id == b.id; }))
            {
                const auto candidate = measureBundle(retry, registeredOrder, activeTracks);
                if (candidate.weakPoints < original.weakPoints && candidate.rms < original.rms)
                {
                    bundleResult = std::move(retry);
                    result.diagnostics.push_back({DiagnosticSeverity::Info, "incremental_parallax_recovered",
                        "track-balanced final adjustment improved parallax and reprojection at full coverage"});
                }
            }
        }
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
    if (registeredImageIds.empty() || !result.initialPairId || problem.verifiedPairs.empty() || result.points.empty())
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
    std::unordered_set<EntityId> registered = registeredImageIds;

    while (true)
    {
        if (callbacks.shouldCancel && callbacks.shouldCancel())
        {
            return true;
        }
        if (registered.size() == geometryProblem.images.size())
        {
            break;
        }
        const auto selected = registration::detail::selectNextPose(
            geometryProblem.images, tracks, result.points, registered, true);
        if (!selected)
        {
            break;
        }
        for (ImageInput& image : geometryProblem.images)
        {
            if (image.id == selected->imageId)
            {
                image.camera = reposedCamera(image, selected->pose);
                break;
            }
        }
        registered.insert(selected->imageId);
        registeredImageIds = registered;
        registeredOrder.push_back(selected->imageId);
        if (!refineRegisteredBundle(registeredOrder, tracks, options, geometryProblem, result))
        {
            result.points = triangulatePointResults(tracks, geometryProblem, &registered);
            const Diagnostic diagnostic{DiagnosticSeverity::Warning,
                                        "incremental_bundle_skipped",
                                        "incremental frame bundle adjustment did not produce a usable solution"};
            result.diagnostics.push_back(diagnostic);
            publishDiagnostic(diagnostic, callbacks);
        }
        result.diagnostics.push_back({DiagnosticSeverity::Info, "incremental_camera_registered",
                                      "registered image " + std::to_string(selected->imageId) + " with " +
                                          std::to_string(selected->support) + " independent 3D/2D inliers"});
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
            !validMeasurement(observation))
        {
            addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                          "invalid_observation", "raw observations require unique IDs, known images, finite pixels and positive finite scales");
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
                observation.trackId != track.id || !validMeasurement(observation))
            {
                addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                              "invalid_observation", "observations require unique IDs, known images, owning tracks, finite pixels and positive finite scales");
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

    if (options.initializeFromTracks)
    {
        auto raw = registration::detail::reconstructTracks(problem, options, callbacks);
        if (raw.succeeded() || raw.status == Status::PartialSuccess)
            publishTracks(problem.tracks, raw);
        for (const auto& diagnostic : raw.diagnostics)
            publishDiagnostic(diagnostic, callbacks);
        return raw;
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
    auto bestTrial = initialization::selectBestInitialPairTrial(problem, tracks, options);
    if (bestTrial)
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
    const TriangulationAttempts attempts =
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
    if (bestTrial)
    {
        // Start from exactly the structure used by the speculative resection.
        result.points = std::move(bestTrial->bundle.points);
        result.diagnostics.insert(result.diagnostics.end(), bestTrial->bundle.diagnostics.begin(),
                                  bestTrial->bundle.diagnostics.end());
    }
    else if (twoViewInitialization && twoViewInitialization->succeeded())
    {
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
        publishIncompleteReconstruction(result, attempts.unsupportedPair && !attempts.supportedPair, callbacks);
    }
    return result;
}

} // namespace plasfm
