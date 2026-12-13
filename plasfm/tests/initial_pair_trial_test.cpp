#include "plasfm/initialization/initial_pair_trial.hpp"

#include <placamera/frame_camera.h>

#include <array>
#include <cassert>
#include <cmath>
#include <memory>

int main()
{
    const placamera::FrameId frame{"trial-world"};
    placamera::FrameIntrinsics intrinsics;
    intrinsics.focalX = 160.0;
    intrinsics.focalY = 160.0;
    intrinsics.principalX = 100.0;
    intrinsics.principalY = 80.0;
    const auto definition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"trial-definition"}, intrinsics,
        placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter, frame);
    const auto first = std::make_shared<placamera::FramePinholeModel>(placamera::FramePinholeModel::create(
        placamera::CameraInstanceId{"trial-first"}, placamera::ImageId{"trial-first"}, definition,
        placamera::ImageSize{200, 160}, placamera::Pose::create(
            frame, {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0})));
    const auto second = std::make_shared<placamera::FramePinholeModel>(placamera::FramePinholeModel::create(
        placamera::CameraInstanceId{"trial-second"}, placamera::ImageId{"trial-second"}, definition,
        placamera::ImageSize{200, 160}, placamera::Pose::create(
            frame, {1.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0})));

    plasfm::Problem problem;
    problem.images = {{1, first->imageId(), first}, {2, second->imageId(), second}};
    plasfm::VerifiedPair pair;
    pair.id = 77;
    pair.firstImageId = 1;
    pair.secondImageId = 2;
    std::vector<plasfm::TrackInput> tracks;
    const std::array<placamera::Vector3, 10> points{{
        {{-1.0, -0.6, 4.0}}, {{0.2, -0.5, 4.5}}, {{1.0, -0.3, 5.0}},
        {{-0.6, 0.1, 5.5}}, {{0.5, 0.2, 6.0}}, {{1.1, 0.5, 4.2}},
        {{-1.2, 0.7, 5.2}}, {{0.0, 1.0, 6.5}}, {{0.8, -0.1, 5.8}},
        {{-0.3, 0.6, 4.8}}}};
    plasfm::EntityId observationId = 1000;
    plasfm::EntityId matchId = 2000;
    for (std::size_t index = 0; index < points.size(); ++index)
    {
        const placamera::GroundCoordinate ground{frame, points[index]};
        const auto firstProjection = first->groundToImage(ground);
        const auto secondProjection = second->groundToImage(ground);
        assert(firstProjection && secondProjection);
        problem.observations.push_back({observationId, 1, 100 + index, firstProjection.value().image, 1.0, std::nullopt});
        problem.observations.push_back({observationId + 1, 2, 100 + index, secondProjection.value().image, 1.0, std::nullopt});
        pair.inliers.push_back({matchId, observationId, observationId + 1});
        plasfm::TrackInput track;
        track.id = 100 + index;
        track.observations = {
            problem.observations[problem.observations.size() - 2],
            problem.observations[problem.observations.size() - 1]};
        tracks.push_back(std::move(track));
        observationId += 2;
        ++matchId;
    }
    problem.verifiedPairs.push_back(pair);

    const auto candidate = plasfm::initialization::selectInitialPair(problem.verifiedPairs);
    assert(candidate.has_value());
    const auto trial = plasfm::initialization::evaluateInitialPairTrial(problem, tracks, *candidate);
    assert(trial.succeeded());
    assert(trial.score.firstImageId == 1);
    assert(trial.score.secondImageId == 2);
    assert(trial.score.pointCount >= 8);
    assert(std::isfinite(trial.score.reprojectionError));
    assert(trial.score.accuracy >= 0.0);
    const auto best = plasfm::initialization::selectBestInitialPairTrial(problem, tracks);
    assert(best.has_value());
    assert(best->candidate.pairId == pair.id);
    return 0;
}
