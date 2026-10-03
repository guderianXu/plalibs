#include "plasfm/geometry/camera_geometry.hpp"

#include <placamera/frame_camera.h>

#include <cassert>
#include <cmath>
#include <memory>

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

    const placamera::GroundCoordinate wrongFrame{placamera::FrameId{"other"}, {0.0, 0.0, 5.0}};
    const auto invalid = plasfm::geometry::project(*first, wrongFrame);
    assert(invalid.status == plasfm::geometry::Status::InvalidInput);
    return 0;
}
