#include "plasfm/sfm.hpp"

#include <placamera/frame_camera.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>

namespace
{

std::shared_ptr<const placamera::FramePinholeModel> makeCamera(
    const placamera::FrameId& frame, const char* instance, const char* image, double centerX)
{
    placamera::FrameIntrinsics intrinsics;
    intrinsics.focalX = 700.0;
    intrinsics.focalY = 700.0;
    intrinsics.principalX = 400.0;
    intrinsics.principalY = 300.0;
    const auto definition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"component-reconstruction-definition"}, intrinsics,
        placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter, frame);
    const placamera::RotationMatrix identity{{1.0, 0.0, 0.0,
                                               0.0, 1.0, 0.0,
                                               0.0, 0.0, 1.0}};
    return std::make_shared<const placamera::FramePinholeModel>(
        placamera::FramePinholeModel::create(
            placamera::CameraInstanceId(instance), placamera::ImageId(image), definition,
            placamera::ImageSize{800, 600}, placamera::Pose::create(frame, {centerX, 0.0, 0.0}, identity)));
}

} // namespace

int main()
{
    const placamera::FrameId frame{"component-reconstruction-world"};
    plasfm::Problem problem;
    const auto first = makeCamera(frame, "component-a-first", "component-a-first", 0.0);
    const auto second = makeCamera(frame, "component-a-second", "component-a-second", 1.0);
    // Give the second disconnected pair a different physical baseline. Its
    // local reconstruction therefore has a different arbitrary scale and the
    // integration test must exercise the fitted Sim(3), rather than only an
    // identity transform.
    const auto third = makeCamera(frame, "component-b-first", "component-b-first", 5.0);
    const auto fourth = makeCamera(frame, "component-b-second", "component-b-second", 7.0);
    problem.images = {{1, first->imageId(), first}, {2, second->imageId(), second},
                      {3, third->imageId(), third}, {4, fourth->imageId(), fourth}};

    plasfm::EntityId observationId = 1000;
    plasfm::EntityId matchId = 2000;
    std::array<std::vector<plasfm::EntityId>, 2> firstObservations;
    for (std::size_t component = 0; component < 2; ++component)
    {
        const plasfm::EntityId firstImageId = component == 0 ? 1 : 3;
        const plasfm::EntityId secondImageId = component == 0 ? 2 : 4;
        const auto& firstCamera = component == 0 ? first : third;
        const auto& secondCamera = component == 0 ? second : fourth;
        plasfm::VerifiedPair pair;
        pair.id = 500 + component;
        pair.firstImageId = firstImageId;
        pair.secondImageId = secondImageId;
        for (std::size_t index = 0; index < 8; ++index)
        {
            const placamera::GroundCoordinate point{
                frame,
                {-0.8 + static_cast<double>(index % 4) * 0.5,
                 -0.5 + static_cast<double>(index / 4) * 0.6,
                 4.0 + static_cast<double>(index % 3) * 0.5}};
            const auto firstProjection = firstCamera->groundToImage(point);
            const auto secondProjection = secondCamera->groundToImage(point);
            if (!firstProjection || !secondProjection)
            {
                return 1;
            }
            const plasfm::Observation firstObservation{
                observationId++, firstImageId, 0, firstProjection.value().image, 1.0, std::nullopt};
            const plasfm::Observation secondObservation{
                observationId++, secondImageId, 0, secondProjection.value().image, 1.0, std::nullopt};
            problem.observations.push_back(firstObservation);
            problem.observations.push_back(secondObservation);
            firstObservations[component].push_back(firstObservation.id);
            pair.inliers.push_back({matchId++, firstObservation.id, secondObservation.id});
        }
        problem.verifiedPairs.push_back(std::move(pair));
    }

    const plasfm::Result independent = plasfm::run(problem);
    if (independent.status != plasfm::Status::PartialSuccess || independent.succeeded() ||
        independent.components.size() != 2 || independent.points.size() != 16 ||
        independent.cameras.size() != 4 ||
        !std::all_of(independent.cameras.begin(), independent.cameras.end(),
                     [](const plasfm::CameraResult& camera) { return camera.registered; }) ||
        std::none_of(independent.diagnostics.begin(), independent.diagnostics.end(),
                     [](const plasfm::Diagnostic& diagnostic) { return diagnostic.code == "component_merge_pending"; }))
    {
        return 1;
    }

    if (independent.attempts.empty() || independent.attempts.back().work.elapsedSeconds <= 0 ||
        independent.attempts.back().method != plasfm::AttemptMethod::Components)
        return 1;
    plasfm::Problem withIsolated = problem;
    const auto isolated = makeCamera(frame, "component-isolated", "component-isolated", 10.0);
    withIsolated.images.push_back({5, isolated->imageId(), isolated});
    const plasfm::Result isolatedResult = plasfm::run(withIsolated);
    const auto isolatedCamera = std::find_if(
        isolatedResult.cameras.begin(), isolatedResult.cameras.end(),
        [](const plasfm::CameraResult& camera) { return camera.imageId == 5; });
    if (isolatedResult.status != plasfm::Status::PartialSuccess || isolatedResult.cameras.size() != 5 ||
        isolatedResult.components.size() != 3 || isolatedCamera == isolatedResult.cameras.end() ||
        isolatedCamera->registered || isolatedCamera->model != isolated ||
        isolatedResult.registrationFailures.size() != 1 ||
        isolatedResult.registrationFailures.front().reason != "no_input_observations")
    {
        return 1;
    }

    problem.componentTies = {
        {900, firstObservations[0][0], firstObservations[1][0]},
        {901, firstObservations[0][1], firstObservations[1][1]},
        {902, firstObservations[0][2], firstObservations[1][2]},
        {903, firstObservations[0][4], firstObservations[1][4]},
        // A repeated observation pair must not receive twice the Sim(3) weight.
        {904, firstObservations[0][0], firstObservations[1][0]}};

    const plasfm::Result result = plasfm::run(problem);
    if (result.status != plasfm::Status::Success || !result.succeeded() || result.components.size() != 1 ||
        result.cameras.size() != 4 ||
        std::count_if(result.cameras.begin(), result.cameras.end(), [](const plasfm::CameraResult& camera) {
            return camera.registered;
        }) != 4)
    {
        return 1;
    }
    if (result.attempts.back().work.finalBundle.calls == 0 ||
        std::any_of(result.points.begin(), result.points.end(), [&](const auto& p) {
            return p.componentId != result.components.front().id;
        }))
        return 1;
    auto grouped = problem;
    for (auto& image : grouped.images)
        image.calibrationGroupId = image.id < 3 ? 51 : 88;
    plasfm::Options masks;
    masks.intrinsicPolicy = plasfm::IntrinsicPolicy::Mask;
    masks.intrinsicGroupMasks[51][4] = true;
    masks.intrinsicGroupMasks[88] = {};
    const auto twoLenses = plasfm::run(grouped, masks);
    if (!twoLenses.succeeded() || twoLenses.calibrationGroups.size() != 2 ||
        !twoLenses.effectiveIntrinsicMask[4] ||
        std::any_of(twoLenses.calibrationGroups.begin(), twoLenses.calibrationGroups.end(),
            [&](const auto& g) { return g.effectiveIntrinsicMask != masks.intrinsicGroupMasks.at(g.groupId); }))
        return 1;
    const auto pending = std::find_if(
        result.diagnostics.begin(), result.diagnostics.end(), [](const plasfm::Diagnostic& diagnostic) {
            return diagnostic.code == "component_merge_pending";
        });
    const auto globalBundle = std::find_if(
        result.diagnostics.begin(), result.diagnostics.end(), [](const plasfm::Diagnostic& diagnostic) {
            return diagnostic.code == "global_bundle_solved";
        });
    if (pending != result.diagnostics.end() || globalBundle == result.diagnostics.end())
    {
        return 1;
    }

    const auto pointForObservation = [&](plasfm::EntityId observationId) {
        return std::find_if(result.points.begin(), result.points.end(), [&](const plasfm::PointResult& point) {
            return std::find(point.observationIds.begin(), point.observationIds.end(), observationId) !=
                   point.observationIds.end();
        });
    };
    for (const std::size_t index : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{4}})
    {
        const auto target = pointForObservation(firstObservations[0][index]);
        const auto source = pointForObservation(firstObservations[1][index]);
        if (target == result.points.end() || source == result.points.end())
        {
            return 1;
        }
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            if (std::abs(target->position.position[axis] - source->position.position[axis]) > 0.1)
            {
                return 1;
            }
        }
    }
    return 0;
}
