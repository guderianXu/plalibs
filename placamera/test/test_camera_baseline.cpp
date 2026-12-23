#include <platest/platest.hpp>

#include <array>
#include <string>

#include <placamera/camera_baseline.h>

namespace placamera
{
    namespace
    {

        placamera::FramePinholeModel makeCamera(const std::array<double, 3>& center,
                                                bool depthAxisFlipped = false,
                                                const std::string& frameName = "baseline-world")
        {
            const placamera::FrameId frame(frameName);
            const auto definition =
                placamera::FramePinholeDefinition::create(placamera::CameraDefinitionId("baseline-definition"),
                                                          placamera::FrameIntrinsics{100.0, 100.0, 32.0, 32.0},
                                                          {},
                                                          placamera::PixelConvention::PixelCenter,
                                                          frame,
                                                          depthAxisFlipped);
            return placamera::FramePinholeModel::create(
                placamera::CameraInstanceId("baseline-instance"),
                placamera::ImageId("baseline-image"),
                definition,
                {64, 64},
                placamera::Pose::create(frame, center, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}));
        }

    } // namespace

    PT_TEST(CameraBaselineTest, CalculatesPhysicalCameraCenterDistance)
    {
        const auto first = makeCamera({{0.0, 0.0, 0.0}});
        const auto second = makeCamera({{3.0, 4.0, 0.0}});

        const placamera::CameraBaseline baseline = placamera::CameraBaseline::evaluate(first, second);
        PT_EXPECT_TRUE(baseline.isValid());
        PT_EXPECT_DOUBLE_EQ(baseline.length(), 5.0);
        PT_EXPECT_FALSE(baseline.hasPointGeometry());
        PT_EXPECT_FALSE(baseline.triangulationAngleDeg().has_value());
    }

    PT_TEST(CameraBaselineTest, CalculatesPointGeometryAndDepthToBaselineRatio)
    {
        const auto first = makeCamera({{0.0, 0.0, 0.0}});
        const auto second = makeCamera({{1.0, 0.0, 0.0}});

        const placamera::CameraBaseline baseline =
            placamera::CameraBaseline::evaluate(first, second, {{0.0, 0.0, 10.0}});
        PT_ASSERT_TRUE(baseline.isValid());
        PT_ASSERT_TRUE(baseline.hasPointGeometry());
        PT_ASSERT_TRUE(baseline.triangulationAngleDeg().has_value());
        PT_ASSERT_TRUE(baseline.meanDepthToBaselineRatio().has_value());
        PT_EXPECT_NEAR(*baseline.triangulationAngleDeg(), 5.7105931375, 1e-8);
        PT_EXPECT_TRUE(baseline.isPointInFrontOfBothCameras());
        PT_EXPECT_NEAR(*baseline.meanDepthToBaselineRatio(), 10.0, 1e-12);
    }

    PT_TEST(CameraBaselineTest, RespectsFlippedPhysicalDepthAxis)
    {
        const auto first = makeCamera({{0.0, 0.0, 0.0}}, true);
        const auto second = makeCamera({{1.0, 0.0, 0.0}}, true);

        const placamera::CameraBaseline baseline =
            placamera::CameraBaseline::evaluate(first, second, {{0.0, 0.0, -10.0}});
        PT_EXPECT_TRUE(baseline.isPointInFrontOfBothCameras());
        PT_ASSERT_TRUE(baseline.meanDepthToBaselineRatio().has_value());
        PT_EXPECT_NEAR(*baseline.meanDepthToBaselineRatio(), 10.0, 1e-12);
    }

    PT_TEST(CameraBaselineTest, RejectsCoincidentCameraCenters)
    {
        const auto first = makeCamera({{1.0, 2.0, 3.0}});
        const auto second = makeCamera({{1.0, 2.0, 3.0}});

        const placamera::CameraBaseline baseline =
            placamera::CameraBaseline::evaluate(first, second, {{1.0, 2.0, 10.0}});
        PT_EXPECT_FALSE(baseline.isValid());
        PT_EXPECT_DOUBLE_EQ(baseline.length(), 0.0);
        PT_EXPECT_FALSE(baseline.hasPointGeometry());
    }

    PT_TEST(CameraBaselineTest, RejectsDifferentCoordinateFrames)
    {
        const auto first = makeCamera({{0.0, 0.0, 0.0}}, false, "baseline-world");
        const auto second = makeCamera({{1.0, 0.0, 0.0}}, false, "another-world");

        const placamera::CameraBaseline baseline =
            placamera::CameraBaseline::evaluate(first, second, {{0.0, 0.0, 10.0}});
        PT_EXPECT_FALSE(baseline.isValid());
        PT_EXPECT_FALSE(baseline.hasPointGeometry());
    }

} // namespace placamera
