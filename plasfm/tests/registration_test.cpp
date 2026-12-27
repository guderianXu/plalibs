#include "plasfm/registration/resection.hpp"
#include "plasfm/registration/incremental.hpp"

#include <placamera/frame_camera.h>
#include <placamera/frame_numeric_state.h>

#include <cassert>
#include <cmath>
#include <iostream>
#include <memory>

namespace
{

std::shared_ptr<const placamera::FramePinholeModel> makeCamera()
{
    const placamera::FrameId frame("world");
    placamera::FrameIntrinsics intrinsics;
    intrinsics.focalX = 160.0;
    intrinsics.focalY = 160.0;
    intrinsics.principalX = 100.0;
    intrinsics.principalY = 80.0;
    const auto definition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId("resection-definition"), intrinsics,
        placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter,
        frame);
    return std::make_shared<const placamera::FramePinholeModel>(
        placamera::FramePinholeModel::create(
            placamera::CameraInstanceId("resection-camera"),
            placamera::ImageId("resection-image"), definition,
            placamera::ImageSize{200, 160},
            placamera::Pose::create(frame, {0.6, -0.2, 0.1},
                                    {1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                                     0.0, 0.0, 1.0})));
}

} // namespace

int main()
{
    const auto camera = makeCamera();
    plasfm::ImageInput image{1, camera->imageId(), camera};
    std::vector<plasfm::registration::ResectionObservation> observations;
    for (std::size_t index = 0; index < 10; ++index)
    {
        const placamera::GroundCoordinate ground{
            placamera::FrameId("world"),
            {static_cast<double>(index % 5) * 0.4 - 0.7,
             static_cast<double>(index / 5) * 0.5 - 0.2,
             4.0 + static_cast<double>(index % 3) * 0.5}};
        const auto projection = camera->groundToImage(ground);
        assert(projection);
        observations.push_back({100 + index, ground, projection.value().image});
    }
    const auto result = plasfm::registration::estimateFramePose(image, observations);
    assert(result.succeeded());
    assert(result.acceptedTrackIds.size() == observations.size());
    assert(std::abs(result.pose->center[0] - 0.6) < 1.0e-6);
    assert(std::abs(result.pose->center[1] + 0.2) < 1.0e-6);
    assert(std::abs(result.pose->center[2] - 0.1) < 1.0e-6);

    std::vector<plasfm::TrackInput> tracks;
    std::vector<plasfm::PointResult> points;
    for (std::size_t index = 0; index < observations.size(); ++index)
    {
        plasfm::TrackInput track;
        track.id = observations[index].trackId;
        track.observations.push_back({2000 + index, image.id, track.id, observations[index].pixel, 1.0, std::nullopt});
        tracks.push_back(track);
        points.push_back({track.id, observations[index].point, {}});
    }
    const auto incremental = plasfm::registration::registerNextImage(image, tracks, points);
    assert(incremental.succeeded());
    assert(incremental.acceptedTrackIds.size() == points.size());

    const auto selected = plasfm::registration::selectNextImage(
        {{1, 5}, {2, 5}, {3, 4}}, {});
    assert(selected.has_value());
    assert(selected->imageId == 2);

    // The input extrinsics are unknown. Four non-collinear inliers must
    // disambiguate a three-point hypothesis, even with a bad fifth match.
    image.camera = std::make_shared<const placamera::FramePinholeModel>(
        camera->withPose(camera->instanceId(), placamera::Pose::create(
            camera->groundFrame(), {}, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0})));
    std::vector<plasfm::registration::ResectionObservation> sparse{
        observations[0], observations[3], observations[5], observations[7], observations[9]};
    sparse[1].pixel.sample += 40.0;
    const auto tooFew = plasfm::registration::estimateFramePose(image, sparse);
    if (tooFew.succeeded() || tooFew.independentCorrespondences != 5 || tooFew.poseTested)
    {
        return 1;
    }
    plasfm::registration::ResectionOptions recovery;
    recovery.minimumCorrespondences = 4;
    recovery.maximumReprojectionErrorPixels = 0.1;
    const auto recovered = plasfm::registration::estimateFramePose(image, sparse, recovery);
    if (!recovered.succeeded() || !recovered.pose || !recovered.poseTested ||
        recovered.geometricInliers != 4 || recovered.positiveDepth < 4 ||
        recovered.acceptedTrackIds != std::vector<plasfm::EntityId>{100, 105, 107, 109} ||
        std::abs(recovered.pose->center[0] - 0.6) > 1.0e-5 ||
        std::abs(recovered.pose->center[1] + 0.2) > 1.0e-5 ||
        std::abs(recovered.pose->center[2] - 0.1) > 1.0e-5)
    {
        std::cerr << "sparse resection failed to recover the four independent inliers\n";
        return 1;
    }
    sparse.pop_back();
    if (plasfm::registration::estimateFramePose(image, sparse, recovery).succeeded())
    {
        std::cerr << "a minimal sample without independent support was accepted\n";
        return 1;
    }
    sparse[1] = sparse[0];
    sparse[1].trackId = 999;
    const auto duplicate = plasfm::registration::estimateFramePose(image, sparse, recovery);
    if (duplicate.succeeded() || duplicate.independentCorrespondences != 3 || duplicate.poseTested)
    {
        std::cerr << "a duplicated measurement counted as independent support\n";
        return 1;
    }
    observations[1].pixel.line += 30.0;
    observations[8].pixel.sample -= 25.0;
    const auto robust = plasfm::registration::estimateFramePose(image, observations);
    if (!robust.succeeded() || robust.acceptedTrackIds.size() != 8 ||
        std::abs(robust.pose->center[0] - 0.6) > 1.0e-5)
    {
        std::cerr << "resection failed with two inconsistent measurements\n";
        return 1;
    }

    // The bounded search must recover a rotated camera from 32 noisy
    // measurements and reject the other eight inconsistent ones.
    auto truth = placamera::FramePinholeNumericState::fromModel(*camera);
    truth.applyPoseDelta({0.09, -0.04, 0.12, 0.1, -0.15, 0.03});
    std::vector<plasfm::registration::ResectionObservation> noisy;
    std::vector<plasfm::EntityId> expectedIds;
    for (int i = 0; i < 40; ++i)
    {
        const placamera::GroundCoordinate point{camera->groundFrame(),
            {0.5 * (i % 8) - 1.2, 0.45 * (i / 8) - 1.0, 4.0 + 0.35 * (i % 7)}};
        auto pixel = truth.groundToImage(point).value().image;
        pixel.sample += 0.12 * std::sin(i);
        pixel.line += 0.09 * std::cos(i);
        const auto id = static_cast<plasfm::EntityId>(300 + i);
        if (i % 5 == 0)
            pixel.sample += 22.0;
        else
            expectedIds.push_back(id);
        noisy.push_back({id, point, pixel});
    }
    const auto refined = plasfm::registration::estimateFramePose(image, noisy);
    if (!refined.succeeded() || !refined.pose || refined.acceptedTrackIds != expectedIds)
        return 1;
    const auto& c = refined.pose->center;
    if (std::hypot(c[0] - 0.7, c[1] + 0.35, c[2] - 0.13) > 0.01)
        return 1;

    // A change of scene units scales translation but not the angular
    // derivatives. It must not change the set of supported measurements.
    constexpr double unitScale = 1.0e8;
    for (auto& obs : noisy)
        for (double& coord : obs.point.position)
            coord *= unitScale;
    const auto scaled = plasfm::registration::estimateFramePose(image, noisy);
    if (!scaled.succeeded() || !scaled.pose || scaled.acceptedTrackIds != expectedIds)
        return 1;
    for (std::size_t i = 0; i < c.size(); ++i)
        if (std::abs(scaled.pose->center[i] / unitScale - c[i]) > 1.0e-5)
            return 1;
    return 0;
}
