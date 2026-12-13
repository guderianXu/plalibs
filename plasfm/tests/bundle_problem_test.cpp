#include "plasfm/bundle/frame_bundle.hpp"

#include <cassert>
#include <cmath>
#include <memory>

namespace
{

std::shared_ptr<const placamera::FramePinholeModel> makeCamera(
    const char* instance, const char* image, double centerX)
{
    const placamera::FrameId frame("world");
    placamera::FrameIntrinsics intrinsics;
    intrinsics.focalX = 100.0;
    intrinsics.focalY = 100.0;
    intrinsics.principalX = 100.0;
    intrinsics.principalY = 80.0;
    const auto definition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId("definition"), intrinsics,
        placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter,
        frame);
    return std::make_shared<const placamera::FramePinholeModel>(
        placamera::FramePinholeModel::create(
            placamera::CameraInstanceId(instance), placamera::ImageId(image),
            definition, placamera::ImageSize{200, 160},
            placamera::Pose::create(frame, {centerX, 0.0, 0.0},
                                    {1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
                                     0.0, 0.0, 1.0})));
}

} // namespace

int main()
{
    plasfm::ImageInput first{1, placamera::ImageId("image-0"), makeCamera("camera-0", "image-0", 0.0)};
    plasfm::ImageInput second{2, placamera::ImageId("image-1"), makeCamera("camera-1", "image-1", 1.0)};
    std::vector<plasfm::TrackInput> tracks;
    for (std::size_t index = 0; index < 12; ++index)
    {
        const placamera::GroundCoordinate ground{
            placamera::FrameId("world"),
            {static_cast<double>(index % 4) * 0.3 - 0.4,
             static_cast<double>(index / 4) * 0.25 - 0.25,
             4.0 + static_cast<double>(index % 3) * 0.2}};
        const auto firstProjection = first.camera->groundToImage(ground);
        const auto secondProjection = second.camera->groundToImage(ground);
        assert(firstProjection && secondProjection);
        plasfm::TrackInput track;
        track.id = 100 + index;
        track.observations = {
            {1000 + index * 2, first.id, track.id, firstProjection.value().image, 1.0, std::nullopt},
            {1001 + index * 2, second.id, track.id, secondProjection.value().image, 1.0, std::nullopt}};
        tracks.push_back(std::move(track));
    }

    plasfm::bundle::FrameBundleOptions options;
    options.maxIterations = 4;
    const auto result = plasfm::bundle::solveFrameBundle({first, second}, tracks, options);
    assert(result.succeeded());
    assert(result.cameras.size() == 2);
    assert(result.points.size() == tracks.size());
    assert(result.points.front().observationIds.size() == 2);
    assert(std::abs(result.cameras[0].pose().center[0]) < 1.0e-9);
    assert(std::abs(result.cameras[0].pose().center[1]) < 1.0e-9);
    assert(std::abs(result.cameras[0].pose().center[2]) < 1.0e-9);
    assert(std::abs(std::hypot(result.cameras[1].pose().center[0] - result.cameras[0].pose().center[0],
                               std::hypot(result.cameras[1].pose().center[1] - result.cameras[0].pose().center[1],
                                          result.cameras[1].pose().center[2] - result.cameras[0].pose().center[2])) - 1.0) < 1.0e-6);
    assert(std::isfinite(result.finalCost));
    assert(result.finalCost <= result.initialCost + 1.0e-9);
    return 0;
}
