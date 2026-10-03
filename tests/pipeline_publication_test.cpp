#include "plasfm/sfm.hpp"

#include <placamera/frame_camera.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <memory>
#include <vector>

int main()
{
    const placamera::FrameId frame{"publication-world"};
    placamera::FrameIntrinsics intrinsics;
    intrinsics.focalX = 700.0;
    intrinsics.focalY = 700.0;
    intrinsics.principalX = 400.0;
    intrinsics.principalY = 300.0;
    const auto definition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"publication-definition"}, intrinsics,
        placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter, frame);
    const placamera::RotationMatrix identity{{1.0, 0.0, 0.0,
                                               0.0, 1.0, 0.0,
                                               0.0, 0.0, 1.0}};
    const auto first = std::make_shared<placamera::FramePinholeModel>(placamera::FramePinholeModel::create(
        placamera::CameraInstanceId{"publication-first"}, placamera::ImageId{"publication-first"}, definition,
        placamera::ImageSize{800, 600}, placamera::Pose::create(frame, {0.0, 0.0, 0.0}, identity)));
    const auto second = std::make_shared<placamera::FramePinholeModel>(placamera::FramePinholeModel::create(
        placamera::CameraInstanceId{"publication-second"}, placamera::ImageId{"publication-second"}, definition,
        placamera::ImageSize{800, 600}, placamera::Pose::create(frame, {1.0, 0.0, 0.0}, identity)));

    plasfm::Problem problem;
    problem.images = {{1, first->imageId(), first}, {2, second->imageId(), second}};
    plasfm::VerifiedPair pair;
    pair.id = 900;
    pair.firstImageId = 1;
    pair.secondImageId = 2;
    plasfm::EntityId observationId = 1000;
    plasfm::EntityId matchId = 2000;
    for (std::size_t index = 0; index < 20; ++index)
    {
        const placamera::GroundCoordinate point{
            frame,
            {{-1.0 + static_cast<double>(index % 5) * 0.5,
              -0.7 + static_cast<double>(index / 5) * 0.4,
              4.0 + static_cast<double>(index % 4) * 0.6}}};
        const auto firstProjection = first->groundToImage(point);
        const auto secondProjection = second->groundToImage(point);
        assert(firstProjection && secondProjection);
        const auto firstObservation = plasfm::Observation{
            observationId++, 1, 0, firstProjection.value().image, 1.0, std::nullopt};
        auto secondPixel = secondProjection.value().image;
        secondPixel.sample += 0.35;
        secondPixel.line -= 0.20;
        const auto secondObservation = plasfm::Observation{
            observationId++, 2, 0, secondPixel, 1.0, std::nullopt};
        problem.observations.push_back(firstObservation);
        problem.observations.push_back(secondObservation);
        pair.inliers.push_back({matchId++, firstObservation.id, secondObservation.id});
    }
    problem.verifiedPairs.push_back(pair);

    plasfm::Options options;
    options.bundleMaxIterations = 12;
    std::vector<plasfm::Stage> stages;
    plasfm::Callbacks callbacks;
    callbacks.onProgress = [&stages](plasfm::Stage stage, double) {
        stages.push_back(stage);
    };
    const auto result = plasfm::run(problem, options, callbacks);
    if (result.status != plasfm::Status::NotImplemented || result.cameras.size() != 2 ||
        !result.cameras[0].registered || !result.cameras[1].registered ||
        !result.cameras[1].pose.has_value())
    {
        return 1;
    }
    const auto* publishedModel = dynamic_cast<const placamera::FramePinholeModel*>(
        result.cameras[1].model.get());
    if (publishedModel == nullptr ||
        std::abs(publishedModel->pose().center[0] - result.cameras[1].pose->center[0]) >= 1.0e-12 ||
        std::abs(publishedModel->pose().center[1] - result.cameras[1].pose->center[1]) >= 1.0e-12 ||
        std::abs(publishedModel->pose().center[2] - result.cameras[1].pose->center[2]) >= 1.0e-12)
    {
        return 1;
    }
    if (std::find(stages.begin(), stages.end(), plasfm::Stage::Initialization) == stages.end() ||
        std::find(stages.begin(), stages.end(), plasfm::Stage::BundleAdjustment) == stages.end() ||
        std::find(stages.begin(), stages.end(), plasfm::Stage::Registration) == stages.end())
    {
        return 1;
    }

    bool registrationStarted = false;
    plasfm::Callbacks cancellationCallbacks;
    cancellationCallbacks.onProgress = [&registrationStarted](plasfm::Stage stage, double progress) {
        if (stage == plasfm::Stage::Registration && progress == 0.0)
        {
            registrationStarted = true;
        }
    };
    cancellationCallbacks.shouldCancel = [&registrationStarted]() {
        return registrationStarted;
    };
    const auto cancelled = plasfm::run(problem, options, cancellationCallbacks);
    if (cancelled.status != plasfm::Status::Cancelled || cancelled.cameras.size() != 2 ||
        !cancelled.cameras[0].registered || !cancelled.cameras[1].registered)
    {
        return 1;
    }
    return 0;
}
