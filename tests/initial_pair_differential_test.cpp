#include "plasfm/initialization/initial_pair_trial.hpp"

#include <placamera/frame_camera.h>

#include <array>
#include <cassert>
#include <cmath>
#include <memory>

namespace
{

std::shared_ptr<const placamera::FramePinholeModel> makeCamera(
    const std::shared_ptr<const placamera::FramePinholeDefinition>& definition,
    const char* instance,
    const char* image,
    const placamera::FrameId& frame,
    const placamera::Vector3& center)
{
    return std::make_shared<const placamera::FramePinholeModel>(
        placamera::FramePinholeModel::create(
            placamera::CameraInstanceId{instance}, placamera::ImageId{image}, definition,
            placamera::ImageSize{800, 600},
            placamera::Pose::create(frame, center,
                                    {1.0, 0.0, 0.0,
                                     0.0, 1.0, 0.0,
                                     0.0, 0.0, 1.0})));
}

} // namespace

int main()
{
    const placamera::FrameId frame{"initial-pair-differential"};
    placamera::FrameIntrinsics intrinsics;
    intrinsics.focalX = 700.0;
    intrinsics.focalY = 700.0;
    intrinsics.principalX = 400.0;
    intrinsics.principalY = 300.0;
    const auto definition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"initial-pair-definition"}, intrinsics,
        placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter, frame);

    const auto first = makeCamera(definition, "initial-pair-first", "initial-pair-first", frame,
                                  {{0.0, 0.0, 0.0}});
    const auto second = makeCamera(definition, "initial-pair-second", "initial-pair-second", frame,
                                   {{1.0, 0.0, 0.0}});
    const auto third = makeCamera(definition, "initial-pair-third", "initial-pair-third", frame,
                                  {{0.0, 1.0, 0.0}});

    plasfm::Problem problem;
    problem.images = {{1, first->imageId(), first},
                      {2, second->imageId(), second},
                      {3, third->imageId(), third}};

    plasfm::VerifiedPair strongPair;
    strongPair.id = 101;
    strongPair.firstImageId = 1;
    strongPair.secondImageId = 2;
    plasfm::VerifiedPair weakerPair;
    weakerPair.id = 102;
    weakerPair.firstImageId = 1;
    weakerPair.secondImageId = 3;

    std::vector<plasfm::TrackInput> tracks;
    tracks.reserve(100);
    plasfm::EntityId observationId = 10000;
    plasfm::EntityId matchId = 20000;
    for (std::size_t index = 0; index < 100; ++index)
    {
        const double x = -1.2 + static_cast<double>(index % 10) * 0.25;
        const double y = -0.9 + static_cast<double>(index / 10) * 0.20;
        const double z = 4.0 + static_cast<double>(index % 7) * 0.35 +
                         static_cast<double>(index / 10) * 0.1;
        const placamera::GroundCoordinate ground{frame, {{x, y, z}}};
        const auto firstProjection = first->groundToImage(ground);
        const auto secondProjection = second->groundToImage(ground);
        assert(firstProjection && secondProjection);

        plasfm::TrackInput track;
        track.id = 50000 + index;
        plasfm::Observation firstObservation{
            observationId++, 1, track.id, firstProjection.value().image, 1.0, std::nullopt};
        plasfm::Observation secondObservation{
            observationId++, 2, track.id, secondProjection.value().image, 1.0, std::nullopt};
        track.observations.push_back(firstObservation);
        track.observations.push_back(secondObservation);
        problem.observations.push_back(firstObservation);
        problem.observations.push_back(secondObservation);
        strongPair.inliers.push_back({matchId++, firstObservation.id, secondObservation.id});

        // Keep a smaller, independently verified candidate in the same input.
        // Its observations are exact too; the expected winner therefore comes
        // from the documented point-count tier rather than numerical luck.
        if (index < 8)
        {
            const auto thirdProjection = third->groundToImage(ground);
            assert(thirdProjection);
            plasfm::Observation thirdObservation{
                observationId++, 3, track.id, thirdProjection.value().image, 1.0, std::nullopt};
            track.observations.push_back(thirdObservation);
            problem.observations.push_back(thirdObservation);
            weakerPair.inliers.push_back({matchId++, firstObservation.id, thirdObservation.id});
        }
        tracks.push_back(std::move(track));
    }
    problem.verifiedPairs = {strongPair, weakerPair};

    plasfm::Options options;
    options.bundleMaxIterations = 8;
    const auto best = plasfm::initialization::selectBestInitialPairTrial(problem, tracks, options);
    assert(best.has_value());
    assert(best->succeeded());
    assert(best->candidate.pairId == strongPair.id);
    assert(best->score.firstImageId == strongPair.firstImageId);
    assert(best->score.secondImageId == strongPair.secondImageId);
    assert(best->score.pointCount >= 100);
    assert(best->score.pointCountTier == 1);
    assert(std::isfinite(best->score.reprojectionError));
    assert(std::isfinite(best->score.accuracy));

    const auto weaker = plasfm::initialization::evaluateInitialPairTrial(
        problem, tracks,
        plasfm::initialization::InitialPairCandidate{
            weakerPair.id, weakerPair.firstImageId, weakerPair.secondImageId,
            weakerPair.inliers.size()},
        options);
    assert(weaker.succeeded());
    assert(weaker.score.pointCount < best->score.pointCount);
    assert(weaker.score.pointCountTier == 0);
    return 0;
}
