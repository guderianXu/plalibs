#include "plasfm/geometry/camera_geometry.hpp"
#include "plasfm/sfm.hpp"

#include <placamera/frame_camera.h>

#include <cassert>
#include <cmath>
#include <memory>
#include <vector>

int main()
{
    const placamera::FrameId frame{"world"};
    placamera::FrameIntrinsics intrinsics;
    intrinsics.focalX = 100.0;
    intrinsics.focalY = 100.0;
    intrinsics.principalX = 50.0;
    intrinsics.principalY = 50.0;
    const auto definition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"geometry-definition"}, intrinsics,
        placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter, frame);
    const placamera::RotationMatrix rotation{{1.0, 0.0, 0.0,
                                               0.0, 1.0, 0.0,
                                               0.0, 0.0, 1.0}};
    const auto first = std::make_shared<placamera::FramePinholeModel>(placamera::FramePinholeModel::create(
        placamera::CameraInstanceId{"geometry-first"}, placamera::ImageId{"geometry-first"}, definition,
        placamera::ImageSize{100, 100}, placamera::Pose::create(frame, {0.0, 0.0, 0.0}, rotation)));
    const auto second = std::make_shared<placamera::FramePinholeModel>(placamera::FramePinholeModel::create(
        placamera::CameraInstanceId{"geometry-second"}, placamera::ImageId{"geometry-second"}, definition,
        placamera::ImageSize{100, 100}, placamera::Pose::create(frame, {1.0, 0.0, 0.0}, rotation)));

    const placamera::GroundCoordinate point{frame, {0.0, 0.0, 5.0}};
    const auto firstProjection = plasfm::geometry::project(*first, point);
    const auto secondProjection = plasfm::geometry::project(*second, point);
    assert(firstProjection.succeeded());
    assert(secondProjection.succeeded());

    const auto ray = plasfm::geometry::imageToRay(*first, firstProjection.value->image);
    assert(ray.succeeded());
    assert(std::abs(ray.value->origin.position[2]) < 1.0e-9);

    const auto intersection = plasfm::geometry::triangulatePair(
        *first, firstProjection.value->image, *second, secondProjection.value->image);
    assert(intersection.succeeded());
    assert(std::abs(intersection.value->point.position[0] - point.position[0]) < 1.0e-6);
    assert(std::abs(intersection.value->point.position[1] - point.position[1]) < 1.0e-6);
    assert(std::abs(intersection.value->point.position[2] - point.position[2]) < 1.0e-6);

    plasfm::Problem problem;
    problem.images.push_back({1, first->imageId(), first});
    problem.images.push_back({2, second->imageId(), second});
    problem.observations.push_back({10, 1, 0, firstProjection.value->image, 1.0, std::nullopt});
    problem.observations.push_back({20, 2, 0, secondProjection.value->image, 1.0, std::nullopt});
    plasfm::VerifiedPair pair;
    pair.firstImageId = 1;
    pair.secondImageId = 2;
    pair.inliers.push_back({100, 10, 20});
    pair.id = 200;
    problem.verifiedPairs.push_back(pair);
    const auto reconstruction = plasfm::run(problem);
    assert(reconstruction.status == plasfm::Status::NotImplemented);
    assert(reconstruction.points.size() == 1);
    assert(reconstruction.points.front().id == 10);
    assert(reconstruction.points.front().observationIds.size() == 2);
    assert(reconstruction.components.size() == 1);
    assert((reconstruction.components.front().imageIds == std::vector<plasfm::EntityId>{1, 2}));
    assert((reconstruction.components.front().pointIds == std::vector<plasfm::EntityId>{10}));

    const placamera::GroundCoordinate wrongFrame{placamera::FrameId{"other"}, {0.0, 0.0, 5.0}};
    const auto invalid = plasfm::geometry::project(*first, wrongFrame);
    assert(invalid.status == plasfm::geometry::Status::InvalidInput);
    return 0;
}
