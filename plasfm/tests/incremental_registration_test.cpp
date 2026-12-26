#include "plasfm/initialization/initial_pair.hpp"
#include "plasfm/initialization/initial_pair_trial.hpp"
#include "plasfm/initialization/two_view_initialize.hpp"
#include "plasfm/geometry/camera_geometry.hpp"
#include "plasfm/sfm.hpp"

#include <placamera/frame_camera.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <memory>
#include <vector>

namespace
{

std::shared_ptr<const placamera::FramePinholeModel> makeCamera(
    const placamera::FrameId& frame,
    const char* instance,
    const char* image,
    const placamera::Pose& pose)
{
    placamera::FrameIntrinsics intrinsics;
    intrinsics.focalX = 700.0;
    intrinsics.focalY = 700.0;
    intrinsics.principalX = 400.0;
    intrinsics.principalY = 300.0;
    const auto definition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"incremental-definition"}, intrinsics,
        placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter, frame);
    return std::make_shared<const placamera::FramePinholeModel>(
        placamera::FramePinholeModel::create(
            placamera::CameraInstanceId(instance), placamera::ImageId(image), definition,
            placamera::ImageSize{800, 600}, pose));
}

placamera::Pose identityPose(const placamera::FrameId& frame, double x)
{
    const placamera::RotationMatrix identity{{1.0, 0.0, 0.0,
                                               0.0, 1.0, 0.0,
                                               0.0, 0.0, 1.0}};
    return placamera::Pose::create(frame, {x, 0.0, 0.0}, identity);
}

} // namespace

int main()
{
    const placamera::FrameId frame{"incremental-world"};
    const auto first = makeCamera(frame, "incremental-first", "incremental-first", identityPose(frame, 0.0));
    const auto second = makeCamera(frame, "incremental-second", "incremental-second", identityPose(frame, 1.0));

    plasfm::Problem pairProblem;
    pairProblem.images = {{1, first->imageId(), first}, {2, second->imageId(), second}};
    plasfm::VerifiedPair pair;
    pair.id = 700;
    pair.firstImageId = 1;
    pair.secondImageId = 2;

    std::vector<placamera::GroundCoordinate> points;
    points.reserve(12);
    plasfm::EntityId observationId = 1000;
    plasfm::EntityId matchId = 2000;
    for (std::size_t index = 0; index < 12; ++index)
    {
        points.emplace_back(placamera::GroundCoordinate{
            frame,
            {-1.0 + static_cast<double>(index % 4) * 0.7,
             -0.7 + static_cast<double>(index / 4) * 0.7,
             4.5 + static_cast<double>(index % 3) * 0.4}});
        const auto firstProjection = first->groundToImage(points.back());
        const auto secondProjection = second->groundToImage(points.back());
        assert(firstProjection && secondProjection);
        const plasfm::Observation firstObservation{
            observationId++, 1, 0, firstProjection.value().image, 1.0, std::nullopt};
        const plasfm::Observation secondObservation{
            observationId++, 2, 0, secondProjection.value().image, 1.0, std::nullopt};
        pairProblem.observations.push_back(firstObservation);
        pairProblem.observations.push_back(secondObservation);
        pair.inliers.push_back({matchId++, firstObservation.id, secondObservation.id});
    }
    pairProblem.verifiedPairs.push_back(pair);

    const auto candidate = plasfm::initialization::selectInitialPair(pairProblem.verifiedPairs);
    if (!candidate)
    {
        return 1;
    }
    const auto initialized = plasfm::initialization::initializeTwoView(pairProblem, *candidate);
    if (!initialized.succeeded() || !initialized.firstPose || !initialized.secondPose)
    {
        return 1;
    }

    const auto initializedFirst = first->withPose(first->instanceId(), *initialized.firstPose);
    const auto initializedSecond = second->withPose(second->instanceId(), *initialized.secondPose);
    std::vector<placamera::GroundCoordinate> initializedPoints;
    initializedPoints.reserve(points.size());
    for (std::size_t index = 0; index < points.size(); ++index)
    {
        const auto triangulated = plasfm::geometry::triangulatePair(
            initializedFirst, pairProblem.observations[index * 2].pixel,
            initializedSecond, pairProblem.observations[index * 2 + 1].pixel);
        if (!triangulated.succeeded())
        {
            return 1;
        }
        initializedPoints.push_back(triangulated.value->point);
    }

    // Define the third camera in the same gauge selected by the public
    // initializer. The first camera is the initializer's origin, so the
    // triangulated points below are the coordinates used by resection.
    auto thirdCenter = initialized.secondPose->center;
    thirdCenter[0] += 0.35;
    const auto thirdPose = placamera::Pose::create(
        frame, thirdCenter, initialized.secondPose->cameraToWorldRotation);
    const auto third = makeCamera(frame, "incremental-third", "incremental-third", thirdPose);
    pairProblem.images.push_back({3, third->imageId(), third});

    plasfm::VerifiedPair thirdPair;
    thirdPair.id = 701;
    thirdPair.firstImageId = 1;
    thirdPair.secondImageId = 3;
    plasfm::VerifiedPair otherThirdPair;
    otherThirdPair.id = 702;
    otherThirdPair.firstImageId = 2;
    otherThirdPair.secondImageId = 3;
    plasfm::EntityId thirdObservationId = 3000;
    for (std::size_t index = 0; index < initializedPoints.size(); ++index)
    {
        const auto projection = third->groundToImage(initializedPoints[index]);
        if (!projection)
        {
            return 1;
        }
        auto pixel = projection.value().image;
        pixel.sample += 0.15;
        pixel.line -= 0.10;
        const plasfm::Observation thirdObservation{
            thirdObservationId++, 3, 0, pixel, 1.0, std::nullopt};
        pairProblem.observations.push_back(thirdObservation);
        if (index % 3 == 0)
        {
            thirdPair.inliers.push_back({matchId++, pairProblem.observations[index * 2].id,
                                         thirdObservation.id});
        }
        else if (index % 3 == 1)
        {
            otherThirdPair.inliers.push_back({matchId++, pairProblem.observations[index * 2 + 1].id,
                                              thirdObservation.id});
        }
    }
    // The third view has eight resection tracks and fewer than five matches to either view.
    // It can be registered incrementally while the two-view bootstrap stays fixed.
    pairProblem.verifiedPairs.push_back(thirdPair);
    pairProblem.verifiedPairs.push_back(otherThirdPair);

    plasfm::Options options;
    options.bundleMaxIterations = 8;
    options.refineCameraPose = false;
    const auto graph = plasfm::buildTrackGraph(pairProblem.observations, pairProblem.verifiedPairs);
    const auto trial = plasfm::initialization::selectBestInitialPairTrial(pairProblem, graph.tracks, options);
    if (!trial || trial->candidate.pairId != pair.id || trial->score.alignedCameraCount != 3)
    {
        return 1;
    }
    const plasfm::Result result = plasfm::run(pairProblem, options);
    if (result.initialPairId != pair.id || result.status != plasfm::Status::Success || result.cameras.size() != 3 ||
        !result.cameras[0].registered || !result.cameras[1].registered || !result.cameras[2].registered)
    {
        return 1;
    }
    const auto registered = std::find_if(
        result.diagnostics.begin(), result.diagnostics.end(), [](const plasfm::Diagnostic& diagnostic) {
            return diagnostic.code == "incremental_camera_registered";
        });
    if (registered == result.diagnostics.end() || result.points.empty())
    {
        return 1;
    }
    const auto incomplete = std::find_if(
        result.diagnostics.begin(), result.diagnostics.end(), [](const plasfm::Diagnostic& diagnostic) {
            return diagnostic.code == "incremental_registration_incomplete";
        });
    if (incomplete != result.diagnostics.end())
    {
        return 1;
    }

    // Automatic recovery needs five verified supports, even though callers
    // can explicitly request four from the standalone resection solver.
    pairProblem.verifiedPairs[1].inliers.resize(3);
    pairProblem.verifiedPairs[2].inliers.resize(2);
    const auto sparse = plasfm::run(pairProblem, options);
    if (!sparse.succeeded() || !sparse.cameras[2].registered)
        return 1;
    auto inconsistent = pairProblem;
    const auto badId = inconsistent.verifiedPairs[1].inliers.back().secondObservationId;
    for (auto& obs : inconsistent.observations)
        if (obs.id == badId)
            obs.pixel.sample += 50.0;
    const auto rejected = plasfm::run(inconsistent, options);
    if (rejected.status != plasfm::Status::PartialSuccess || rejected.cameras[2].registered)
        return 1;
    pairProblem.verifiedPairs[1].inliers.resize(2);
    const auto insufficient = plasfm::run(pairProblem, options);
    if (insufficient.status != plasfm::Status::PartialSuccess || insufficient.cameras[2].registered)
        return 1;
    return 0;
}
