#include <plasfm/sfm.hpp>

#include <placamera/frame_camera.h>

#include <algorithm>
#include <cassert>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace
{

class StubCameraDefinition final : public placamera::CameraDefinition
{
public:
    StubCameraDefinition()
        : definitionId_("stub-definition"), frame_(placoordinate::CoordinateFrameId{"world"})
    {
    }

    const placamera::CameraDefinitionId& definitionId() const noexcept override { return definitionId_; }
    std::string_view modelType() const noexcept override { return "stub"; }
    int parameterSchemaVersion() const noexcept override { return 1; }
    const placamera::FrameId& groundFrame() const noexcept override { return frame_; }
    placamera::CapabilitySet capabilities() const noexcept override { return {}; }

private:
    placamera::CameraDefinitionId definitionId_;
    placamera::FrameId frame_;
};

class StubRasterModel final : public placamera::RasterModel
{
public:
    explicit StubRasterModel(std::string imageId)
        : instanceId_(imageId + "-instance"), imageId_(std::move(imageId)), frame_("world")
    {
    }

    const placamera::CameraInstanceId& instanceId() const noexcept override { return instanceId_; }
    const placamera::CameraDefinition& definition() const noexcept override { return definition_; }
    const placamera::CameraDefinitionId& definitionId() const noexcept override
    {
        return definition_.definitionId();
    }
    const placamera::ImageId& imageId() const noexcept override { return imageId_; }
    std::string_view modelType() const noexcept override { return "stub"; }
    int parameterSchemaVersion() const noexcept override { return 1; }
    const placamera::FrameId& groundFrame() const noexcept override { return frame_; }
    const placamera::ImageSize& imageSize() const noexcept override { return imageSize_; }
    const std::optional<placamera::TimeReference>& captureTime() const noexcept override { return captureTime_; }
    placamera::CapabilitySet capabilities() const noexcept override { return {}; }

    placamera::EvaluationResult<placamera::Projection> groundToImage(
        const placamera::GroundCoordinate&, const placamera::EvaluationOptions&) const override
    {
        return placamera::EvaluationResult<placamera::Projection>::failure(
            placamera::CameraErrorCode::UnsupportedModel, "stub camera does not project");
    }

    placamera::EvaluationResult<placamera::ImagingLocus> imageToImagingLocus(
        const placamera::ImageCoordinate&, const placamera::EvaluationOptions&) const override
    {
        return placamera::EvaluationResult<placamera::ImagingLocus>::failure(
            placamera::CameraErrorCode::UnsupportedModel, "stub camera does not invert");
    }

private:
    StubCameraDefinition definition_;
    placamera::CameraInstanceId instanceId_;
    placamera::ImageId imageId_;
    placamera::FrameId frame_;
    placamera::ImageSize imageSize_{100, 100};
    std::optional<placamera::TimeReference> captureTime_;
};

} // namespace

int main()
{
    const plasfm::Result result = plasfm::run(plasfm::Problem{});
    assert(result.status == plasfm::Status::InvalidInput);
    assert(!result.diagnostics.empty());
    static_assert(std::is_same_v<decltype(result.cameras),
                                 std::vector<plasfm::CameraResult>>);
    static_assert(std::is_same_v<decltype(result.points),
                                 std::vector<plasfm::PointResult>>);
    static_assert(std::is_same_v<decltype(result.tracks),
                                 std::vector<plasfm::TrackResult>>);
    static_assert(std::is_same_v<decltype(result.components),
                                 std::vector<plasfm::ComponentResult>>);

    plasfm::Problem invalidPairProblem;
    plasfm::ImageInput image{1, placamera::ImageId{"image-1"}, nullptr};
    invalidPairProblem.images.push_back(image);
    plasfm::VerifiedPair pair;
    pair.firstImageId = 1;
    pair.secondImageId = 2;
    invalidPairProblem.verifiedPairs.push_back(pair);
    std::vector<plasfm::Diagnostic> diagnostics;
    assert(!plasfm::validate(invalidPairProblem, &diagnostics));
    bool sawInvalidPair = false;
    for (const auto& diagnostic : diagnostics)
    {
        sawInvalidPair = sawInvalidPair || diagnostic.code == "invalid_verified_pair";
    }
    assert(sawInvalidPair);

    plasfm::Problem trackProblem;
    trackProblem.images.push_back({1, placamera::ImageId{"source-1"},
                                   std::make_shared<StubRasterModel>("source-1")});
    trackProblem.images.push_back({2, placamera::ImageId{"source-2"},
                                   std::make_shared<StubRasterModel>("source-2")});
    trackProblem.observations.push_back({10, 1, 0, {10.0, 20.0}, 1.0, std::nullopt});
    trackProblem.observations.push_back({20, 2, 0, {11.0, 21.0}, 1.0, std::nullopt});
    plasfm::VerifiedPair verifiedPair;
    verifiedPair.firstImageId = 1;
    verifiedPair.secondImageId = 2;
    verifiedPair.inliers.push_back({100, 10, 20});
    verifiedPair.id = 200;
    trackProblem.verifiedPairs.push_back(std::move(verifiedPair));
    auto nonfinite = trackProblem;
    nonfinite.observations[0].pixel.line = std::numeric_limits<double>::quiet_NaN();
    assert(!plasfm::validate(nonfinite));
    auto invalidTrack = trackProblem;
    invalidTrack.verifiedPairs.clear();
    invalidTrack.observations.clear();
    invalidTrack.tracks = {{1, {{10, 1, 1, {1.0, 2.0}, std::numeric_limits<double>::infinity(), std::nullopt}}}};
    assert(!plasfm::validate(invalidTrack));
    const plasfm::Result tracked = plasfm::run(trackProblem);
    if (tracked.status != plasfm::Status::UnsupportedCameraModel || tracked.succeeded() ||
        !tracked.points.empty() || tracked.cameras.size() != 2 ||
        std::any_of(tracked.cameras.begin(), tracked.cameras.end(),
                    [](const plasfm::CameraResult& camera) { return camera.registered; }) ||
        std::none_of(tracked.diagnostics.begin(), tracked.diagnostics.end(),
                     [](const plasfm::Diagnostic& diagnostic) { return diagnostic.code == "unsupported_camera_model"; }))
    {
        return 1;
    }
    assert(tracked.initialPairId.has_value() && *tracked.initialPairId == 200);
    assert(tracked.tracks.size() == 1);
    assert(tracked.tracks.front().id == 10);
    assert((tracked.tracks.front().observationIds == std::vector<plasfm::EntityId>{10, 20}));

    const placamera::FrameId world{"world"};
    const auto definition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"frame"}, placamera::FrameIntrinsics{100.0, 100.0, 50.0, 50.0},
        placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter, world);
    const auto frameCamera = [&](const char* id) {
        return std::make_shared<placamera::FramePinholeModel>(placamera::FramePinholeModel::create(
            placamera::CameraInstanceId{id}, placamera::ImageId{id}, definition,
            placamera::ImageSize{100, 100},
            placamera::Pose::create(world, {}, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0})));
    };
    plasfm::Problem mixedTracks;
    mixedTracks.images = {{1, placamera::ImageId{"frame-1"}, frameCamera("frame-1")},
                          trackProblem.images[1],
                          {3, placamera::ImageId{"frame-3"}, frameCamera("frame-3")}};
    mixedTracks.tracks = {{10, {{10, 1, 10, {10.0, 20.0}}, {20, 2, 10, {11.0, 21.0}}}},
                          {30, {{30, 2, 30, {19.0, 30.0}}, {40, 3, 30, {20.0, 31.0}}}}};
    if (plasfm::run(mixedTracks).status != plasfm::Status::UnsupportedCameraModel)
    {
        return 1;
    }
    plasfm::Problem noPair;
    noPair.images = {trackProblem.images[1]};
    noPair.tracks = {{10, {{20, 2, 10, {11.0, 21.0}}}}};
    if (plasfm::run(noPair).status != plasfm::Status::Failed)
    {
        return 1;
    }

    plasfm::Problem tieProblem;
    tieProblem.images = trackProblem.images;
    tieProblem.tracks = {
        {10, {{10, 1, 10, {10.0, 20.0}, 1.0, std::nullopt}}},
        {20, {{20, 2, 20, {11.0, 21.0}, 1.0, std::nullopt}}}};
    tieProblem.componentTies.push_back({300, 10, 20});
    std::vector<plasfm::Diagnostic> tieDiagnostics;
    if (!plasfm::validate(tieProblem, &tieDiagnostics))
    {
        return 1;
    }
    tieProblem.componentTies.front().secondObservationId = 999;
    tieDiagnostics.clear();
    if (plasfm::validate(tieProblem, &tieDiagnostics))
    {
        return 1;
    }
    return 0;
}
