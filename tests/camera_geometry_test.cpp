#include "plasfm/geometry/camera_geometry.hpp"
#include "plasfm/sfm.hpp"

#include <placamera/frame_camera.h>

#include <algorithm>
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

    const placamera::GroundCoordinate differentialPoint{frame, {0.7, -0.4, 4.5}};
    const auto state = placamera::FramePinholeNumericState::fromModel(*first);
    const auto analytic = plasfm::geometry::projectPointJacobian(state, differentialPoint);
    assert(analytic.succeeded());
    const auto base = state.groundToImage(differentialPoint);
    assert(base);
    for (int axis = 0; axis < 3; ++axis)
    {
        auto shifted = differentialPoint;
        const double epsilon = 1.0e-6 * std::max(1.0, std::abs(shifted.position[static_cast<std::size_t>(axis)]));
        shifted.position[static_cast<std::size_t>(axis)] += epsilon;
        const auto projected = state.groundToImage(shifted);
        assert(projected);
        const double numericalSample =
            (projected.value().image.sample - base.value().image.sample) / epsilon;
        const double numericalLine =
            (projected.value().image.line - base.value().image.line) / epsilon;
        assert(std::abs((*analytic.value)[0][static_cast<std::size_t>(axis)] - numericalSample) < 1.0e-7);
        assert(std::abs((*analytic.value)[1][static_cast<std::size_t>(axis)] - numericalLine) < 1.0e-7);
    }

    const auto checkJacobian = [&](const placamera::FramePinholeModel& model, double tolerance) {
        const auto numericState = placamera::FramePinholeNumericState::fromModel(model);
        const auto differential = plasfm::geometry::projectPointJacobian(numericState, differentialPoint);
        assert(differential.succeeded());
        const auto origin = numericState.groundToImage(differentialPoint);
        assert(origin);
        for (int axis = 0; axis < 3; ++axis)
        {
            auto shifted = differentialPoint;
            const double epsilon = 1.0e-6 *
                                   std::max(1.0, std::abs(shifted.position[static_cast<std::size_t>(axis)]));
            shifted.position[static_cast<std::size_t>(axis)] += epsilon;
            const auto projected = numericState.groundToImage(shifted);
            assert(projected);
            const double numericalSample =
                (projected.value().image.sample - origin.value().image.sample) / epsilon;
            const double numericalLine =
                (projected.value().image.line - origin.value().image.line) / epsilon;
            assert(std::abs((*differential.value)[0][static_cast<std::size_t>(axis)] - numericalSample) < tolerance);
            assert(std::abs((*differential.value)[1][static_cast<std::size_t>(axis)] - numericalLine) < tolerance);
        }
    };

    placamera::BrownConradyDistortion openCvDistortion;
    openCvDistortion.radialK1 = 1.0e-3;
    openCvDistortion.radialK2 = -2.0e-4;
    openCvDistortion.tangentialP1 = 3.0e-4;
    openCvDistortion.tangentialP2 = -2.0e-4;
    const auto openCvDefinition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"geometry-opencv-distortion"}, intrinsics,
        openCvDistortion, placamera::PixelConvention::PixelCenter, frame);
    const auto openCvModel = placamera::FramePinholeModel::create(
        placamera::CameraInstanceId{"geometry-opencv-distortion"},
        placamera::ImageId{"geometry-opencv-distortion"}, openCvDefinition,
        placamera::ImageSize{100, 100}, first->pose());
    checkJacobian(openCvModel, 1.0e-6);

    placamera::BrownConradyDistortion metashapeDistortion = openCvDistortion;
    metashapeDistortion.tangentialConvention = placamera::BrownTangentialConvention::Metashape;
    metashapeDistortion.tangentialP3 = 2.0e-4;
    metashapeDistortion.tangentialP4 = -1.0e-4;
    const auto metashapeDefinition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"geometry-metashape-distortion"}, intrinsics,
        metashapeDistortion, placamera::PixelConvention::PixelCenter, frame);
    const auto metashapeModel = placamera::FramePinholeModel::create(
        placamera::CameraInstanceId{"geometry-metashape-distortion"},
        placamera::ImageId{"geometry-metashape-distortion"}, metashapeDefinition,
        placamera::ImageSize{100, 100}, first->pose());
    checkJacobian(metashapeModel, 1.0e-6);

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
    if (reconstruction.status != plasfm::Status::PartialSuccess || reconstruction.succeeded() ||
        reconstruction.cameras.size() != 2 || reconstruction.cameras[0].registered ||
        reconstruction.cameras[1].registered || reconstruction.points.size() != 1)
    {
        return 1;
    }
    assert(reconstruction.points.size() == 1);
    assert(reconstruction.points.front().id == 10);
    assert(reconstruction.points.front().observationIds.size() == 2);
    assert(reconstruction.components.size() == 1);
    assert((reconstruction.components.front().imageIds == std::vector<plasfm::EntityId>{1, 2}));
    assert((reconstruction.components.front().pointIds == std::vector<plasfm::EntityId>{10}));

    problem.images[1].camera = std::make_shared<const placamera::FramePinholeModel>(
        second->withPose(second->instanceId(), first->pose()));
    problem.observations[1].pixel = problem.observations[0].pixel;
    const auto degenerate = plasfm::run(problem);
    if (degenerate.status != plasfm::Status::Failed || degenerate.succeeded() || !degenerate.points.empty())
    {
        return 1;
    }

    const placamera::GroundCoordinate wrongFrame{placamera::FrameId{"other"}, {0.0, 0.0, 5.0}};
    const auto invalid = plasfm::geometry::project(*first, wrongFrame);
    assert(invalid.status == plasfm::geometry::Status::InvalidInput);
    return 0;
}
