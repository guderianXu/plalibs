#include "plasfm/registration/resection.hpp"
#include "plasfm/registration/incremental.hpp"

#include <placamera/frame_camera.h>

#include <cassert>
#include <cmath>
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
    return 0;
}
