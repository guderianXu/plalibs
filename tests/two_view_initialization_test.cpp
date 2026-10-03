#include "plasfm/geometry/camera_geometry.hpp"
#include "plasfm/initialization/initial_pair.hpp"
#include "plasfm/initialization/two_view_initialize.hpp"
#include "plasfm/sfm.hpp"

#include <placamera/frame_camera.h>

#include <array>
#include <cassert>
#include <cmath>
#include <memory>
#include <optional>

int main()
{
    const placamera::FrameId frame{"world"};
    placamera::FrameIntrinsics intrinsics;
    intrinsics.focalX = 160.0;
    intrinsics.focalY = 160.0;
    intrinsics.principalX = 100.0;
    intrinsics.principalY = 80.0;
    const auto definition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"initializer-definition"}, intrinsics,
        placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter, frame);
    const placamera::RotationMatrix identity{{1.0, 0.0, 0.0,
                                               0.0, 1.0, 0.0,
                                               0.0, 0.0, 1.0}};
    const auto first = std::make_shared<placamera::FramePinholeModel>(placamera::FramePinholeModel::create(
        placamera::CameraInstanceId{"initializer-first"}, placamera::ImageId{"initializer-first"}, definition,
        placamera::ImageSize{200, 160}, placamera::Pose::create(frame, {0.0, 0.0, 0.0}, identity)));
    const auto second = std::make_shared<placamera::FramePinholeModel>(placamera::FramePinholeModel::create(
        placamera::CameraInstanceId{"initializer-second"}, placamera::ImageId{"initializer-second"}, definition,
        placamera::ImageSize{200, 160}, placamera::Pose::create(frame, {1.0, 0.0, 0.0}, identity)));

    plasfm::Problem problem;
    problem.images.push_back({1, first->imageId(), first});
    problem.images.push_back({2, second->imageId(), second});
    plasfm::VerifiedPair pair;
    pair.id = 500;
    pair.firstImageId = 1;
    pair.secondImageId = 2;
    const std::array<placamera::Vector3, 8> points{{
        {{-1.0, -0.6, 4.0}}, {{0.2, -0.5, 4.5}}, {{1.0, -0.3, 5.0}}, {{-0.6, 0.1, 5.5}},
        {{0.5, 0.2, 6.0}}, {{1.1, 0.5, 4.2}}, {{-1.2, 0.7, 5.2}}, {{0.0, 1.0, 6.5}}}};
    plasfm::EntityId observationId = 1000;
    plasfm::EntityId matchId = 2000;
    for (const auto& point : points)
    {
        const auto ground = placamera::GroundCoordinate{frame, point};
        const auto firstProjection = first->groundToImage(ground);
        const auto secondProjection = second->groundToImage(ground);
        assert(firstProjection && secondProjection);
        problem.observations.push_back({observationId, 1, 0, firstProjection.value().image, 1.0, std::nullopt});
        problem.observations.push_back({observationId + 1, 2, 0, secondProjection.value().image, 1.0, std::nullopt});
        pair.inliers.push_back({matchId, observationId, observationId + 1});
        observationId += 2;
        ++matchId;
    }
    problem.verifiedPairs.push_back(pair);

    const auto selected = plasfm::initialization::selectInitialPair(problem.verifiedPairs);
    assert(selected.has_value());
    const auto initialized = plasfm::initialization::initializeTwoView(problem, *selected);
    assert(initialized.succeeded());
    assert(initialized.cheiralityInliers >= 8);
    assert(initialized.acceptedMatchIds.size() >= 8);
    assert(initialized.firstPose->center[0] == 0.0);

    const auto runResult = plasfm::run(problem);
    assert(runResult.status == plasfm::Status::NotImplemented);
    assert(runResult.cameras.size() == 2);
    assert(runResult.cameras[0].pose.has_value());
    assert(runResult.cameras[1].pose.has_value());
    assert(runResult.points.size() >= 8);
    return 0;
}
