#include <placamera/frame_camera.h>
#include <placamera/registry.h>

#include "result_assertions.h"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace
{

    using namespace placamera;

    RasterModelPtr makeFrameModel()
    {
        FrameIntrinsics intrinsics;
        intrinsics.focalX = 100.0;
        intrinsics.focalY = 100.0;
        intrinsics.principalX = 50.0;
        intrinsics.principalY = 50.0;
        const auto definition = FramePinholeDefinition::create(
            CameraDefinitionId("definition"), intrinsics, {}, PixelConvention::PixelCenter, FrameId("world"));
        auto model = FramePinholeModel::create(
            CameraInstanceId("instance"),
            ImageId("image"),
            definition,
            ImageSize{100, 100},
            Pose::create(FrameId("world"), {0.0, 0.0, 0.0}, {{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}}));
        return std::make_shared<const FramePinholeModel>(std::move(model));
    }

    PT_TEST(ModelStateTest, PreservesOpaqueTextPayload)
    {
        const std::string payload("json\0payload", 12);
        const ModelState state = ModelState::fromText("frame_pinhole", 1, "application/json", payload);
        PT_EXPECT_EQ(state.modelType, "frame_pinhole");
        PT_EXPECT_EQ(state.schemaVersion, 1);
        PT_EXPECT_EQ(state.mediaType, "application/json");
        PT_EXPECT_EQ(state.payloadAsText(), payload);
    }

    PT_TEST(ModelRegistryTest, RegistersAndConstructsOpaqueModelFactories)
    {
        ModelRegistry registry;
        PT_ASSERT_TRUE(registry.registerFactory("frame_pinhole",
                                             [](const ModelState& state) -> Result<ModelRegistry::ModelPointer>
                                             {
                                                 if (state.schemaVersion != 1 || state.mediaType != "application/json")
                                                 {
                                                     return Result<ModelRegistry::ModelPointer>::failure(
                                                         CameraErrorCode::InvalidModelState, "unsupported test state");
                                                 }
                                                 return Result<ModelRegistry::ModelPointer>::success(makeFrameModel());
                                             }));
        const auto duplicate =
            registry.registerFactory("frame_pinhole",
                                     [](const ModelState&) -> Result<ModelRegistry::ModelPointer>
                                     { return Result<ModelRegistry::ModelPointer>::success(makeFrameModel()); });
        PT_EXPECT_FALSE(duplicate);
        PT_EXPECT_EQ(duplicate.errorCode(), CameraErrorCode::InvalidModelState);
        PT_EXPECT_TRUE(registry.contains("frame_pinhole"));
        PT_EXPECT_EQ(registry.registeredModelTypes(), std::vector<std::string>{"frame_pinhole"});

        const ModelState state = ModelState::fromText("frame_pinhole", 1, "application/json", "{}");
        auto result = registry.create(state);
        PLACAMERA_ASSERT_OK(result);
        PT_ASSERT_NE(result.value(), nullptr);
        PT_EXPECT_EQ(result.value()->modelType(), "frame_pinhole");
    }

    PT_TEST(ModelRegistryTest, ReportsUnknownAndMalformedStates)
    {
        ModelRegistry registry;
        const ModelState unknown = ModelState::fromText("unknown", 1, "application/octet-stream", "");
        const auto result = registry.create(unknown);
        PT_EXPECT_FALSE(result);
        PT_EXPECT_EQ(result.errorCode(), CameraErrorCode::UnsupportedModel);

        ModelState malformed = unknown;
        malformed.schemaVersion = 0;
        const auto invalid = registry.create(malformed);
        PT_EXPECT_FALSE(invalid);
        PT_EXPECT_EQ(invalid.errorCode(), CameraErrorCode::InvalidModelState);
    }

} // namespace
