#include <placamera/colmap.h>

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

TEST(PlaCameraColmap, ConvertsCameraIntrinsicsAndPose)
{
    const auto parsed_camera = placamera::parseColmapCameraLine("7 SIMPLE_RADIAL 100 80 50 49.5 39.5 0.1");
    ASSERT_TRUE(parsed_camera) << parsed_camera.message();
    const auto& camera = parsed_camera.value();
    EXPECT_EQ(camera.cameraId, 7);

    const auto has_distortion = placamera::colmapHasDistortion(camera);
    ASSERT_TRUE(has_distortion) << has_distortion.message();
    EXPECT_TRUE(has_distortion.value());

    const auto intrinsics = placamera::colmapRasterIntrinsics(camera);
    ASSERT_TRUE(intrinsics) << intrinsics.message();
    EXPECT_DOUBLE_EQ(intrinsics.value().focalX, 50.0);
    EXPECT_DOUBLE_EQ(intrinsics.value().principalX, 49.0);
    EXPECT_DOUBLE_EQ(intrinsics.value().principalY, 39.0);

    const auto pixel = placamera::projectColmapNormalized(camera, 0.2, 0.0);
    ASSERT_TRUE(pixel) << pixel.message();
    EXPECT_NEAR(pixel.value()[0], 59.04, 1.0e-12);

    const auto image =
        placamera::parseColmapImageLine("3 1 0 0 0 1 2 3 7 sample.jpg", placamera::FrameId("test-world"));
    ASSERT_TRUE(image) << image.message();
    EXPECT_EQ(image.value().cameraId, 7);
    EXPECT_EQ(image.value().imageName, "sample.jpg");
    EXPECT_DOUBLE_EQ(image.value().pose.center[0], -1.0);
    EXPECT_DOUBLE_EQ(image.value().pose.center[1], -2.0);
    EXPECT_DOUBLE_EQ(image.value().pose.center[2], -3.0);
}

TEST(PlaCameraColmap, RejectsUnsupportedAndMalformedModels)
{
    const auto unknown = placamera::parseColmapCameraLine("1 UNKNOWN 100 80 1 2 3");
    EXPECT_FALSE(unknown);
    EXPECT_EQ(unknown.errorCode(), placamera::CameraErrorCode::UnsupportedModel);

    const auto malformed = placamera::parseColmapCameraLine("1 PINHOLE 100 80 1 2 3");
    EXPECT_FALSE(malformed);
    EXPECT_EQ(malformed.errorCode(), placamera::CameraErrorCode::UnsupportedModel);

    const auto invalid_pose = placamera::parseColmapImageLine("1 0 0 0 0 0 0 0 1 x.jpg", placamera::FrameId("world"));
    EXPECT_FALSE(invalid_pose);
    EXPECT_EQ(invalid_pose.errorCode(), placamera::CameraErrorCode::ParseFailure);
}

TEST(PlaCameraColmap, MapsOnlyExactBrownConradyModels)
{
    const auto radial = placamera::parseColmapCameraLine("1 RADIAL 100 80 50 49.5 39.5 0.1 -0.02");
    ASSERT_TRUE(radial);
    const auto radial_distortion = placamera::colmapBrownConradyDistortion(radial.value());
    ASSERT_TRUE(radial_distortion) << radial_distortion.message();
    EXPECT_DOUBLE_EQ(radial_distortion.value().radialK1, 0.1);
    EXPECT_DOUBLE_EQ(radial_distortion.value().radialK2, -0.02);

    const auto full =
        placamera::parseColmapCameraLine("2 FULL_OPENCV 100 80 50 51 49.5 39.5 0.1 -0.02 0.003 -0.004 0.005 0 0 0");
    ASSERT_TRUE(full);
    const auto full_distortion = placamera::colmapBrownConradyDistortion(full.value());
    ASSERT_TRUE(full_distortion) << full_distortion.message();
    EXPECT_DOUBLE_EQ(full_distortion.value().radialK3, 0.005);
    EXPECT_DOUBLE_EQ(full_distortion.value().tangentialP1, 0.003);

    const auto rational =
        placamera::parseColmapCameraLine("3 FULL_OPENCV 100 80 50 51 49.5 39.5 0.1 -0.02 0.003 -0.004 0.005 0.006 0 0");
    ASSERT_TRUE(rational);
    const auto rational_mapping = placamera::colmapBrownConradyDistortion(rational.value());
    EXPECT_FALSE(rational_mapping);
    EXPECT_EQ(rational_mapping.errorCode(), placamera::CameraErrorCode::UnsupportedModel);

    const auto fisheye = placamera::parseColmapCameraLine("4 OPENCV_FISHEYE 100 80 50 51 49.5 39.5 0 0 0 0");
    ASSERT_TRUE(fisheye);
    EXPECT_FALSE(placamera::colmapBrownConradyDistortion(fisheye.value()));
}

TEST(PlaCameraColmap, ProjectsAdditionalModelsWithColmapParameterOrder)
{
    // Reference values from the COLMAP equations at (X/Z, Y/Z) = (0.45, -0.35).
    const struct
    {
        const char* row;
        double sample;
        double line;
    } cases[] = {
        {"1 FOV 100 80 50 51 49.5 39.5 0.7", 71.23664137704550, 21.35893117421058},
        {"2 SIMPLE_DIVISION 100 80 50 49.5 39.5 0.17", 72.90298871262802, 20.40878655684488},
        {"3 DIVISION 100 80 50 51 49.5 39.5 -0.19", 70.25959267415814, 22.13405647850120},
        {"4 RAD_TAN_THIN_PRISM_FISHEYE 100 80 50 51 49.5 39.5 "
         "0.12 -0.065 0.021 -0.007 0.004 -0.002 0.016 -0.013 0.008 -0.006 0.004 -0.003",
         70.79793404903188,
         21.81535458167414},
        {"5 SIMPLE_FISHEYE 100 80 50 49.5 39.5", 69.44953986595829, 23.09480232647690},
        {"6 FISHEYE 100 80 50 51 49.5 39.5", 69.44953986595829, 22.77669837300643},
        {"7 EUCM 100 80 50 51 49.5 39.5 0.65 1.2", 69.15517337256028, 23.01022912443550},
        {"8 SKEWED_PINHOLE 100 80 50 51 49.5 39.5 4", 70.1, 21.15},
    };
    for (const auto& test_case : cases)
    {
        SCOPED_TRACE(test_case.row);
        const auto camera = placamera::parseColmapCameraLine(test_case.row);
        ASSERT_TRUE(camera) << camera.message();
        const auto pixel = placamera::projectColmapNormalized(camera.value(), 0.45, -0.35);
        ASSERT_TRUE(pixel) << pixel.message();
        EXPECT_NEAR(pixel.value()[0], test_case.sample, 1.0e-12);
        EXPECT_NEAR(pixel.value()[1], test_case.line, 1.0e-12);

        const auto ray = placamera::unprojectColmapPixel(camera.value(), test_case.sample, test_case.line);
        ASSERT_TRUE(ray) << ray.message();
        const double length = std::hypot(0.45, -0.35, 1.0);
        EXPECT_NEAR(ray.value()[0], 0.45 / length, 1.0e-11);
        EXPECT_NEAR(ray.value()[1], -0.35 / length, 1.0e-11);
        EXPECT_NEAR(ray.value()[2], 1.0 / length, 1.0e-11);
    }
}

TEST(PlaCameraColmap, InvertsExistingFisheyeAndRationalModels)
{
    const char* rows[] = {
        "1 SIMPLE_RADIAL_FISHEYE 100 80 50 49.5 39.5 -0.03",
        "2 RADIAL_FISHEYE 100 80 50 49.5 39.5 0.06 -0.01",
        "3 OPENCV_FISHEYE 100 80 50 51 49.5 39.5 0.07 -0.01 0.012 -0.003",
        "4 THIN_PRISM_FISHEYE 100 80 50 51 49.5 39.5 0.05 -0.06 0.03 -0.05 0.05 -0.01 0.03 -0.02",
        "5 FULL_OPENCV 100 80 50 51 49.5 39.5 0.1 -0.02 0.003 -0.004 0.005 0.06 -0.03 0.016",
    };
    for (const auto* row : rows)
    {
        SCOPED_TRACE(row);
        const auto parsed = placamera::parseColmapCameraLine(row);
        ASSERT_TRUE(parsed) << parsed.message();
        EXPECT_FALSE(placamera::colmapBrownConradyDistortion(parsed.value()));
        const auto projector = placamera::ColmapProjector::create(parsed.value());
        ASSERT_TRUE(projector) << projector.message();
        for (const placamera::Vector3 ray : {placamera::Vector3{0.0, 0.0, 2.0}, {0.9, -0.7, 1.0}, {-0.6, 0.8, 0.9}})
        {
            const auto pixel = projector.value().projectRay(ray);
            ASSERT_TRUE(pixel) << pixel.message();
            const auto recovered = projector.value().unproject(pixel.value()[0], pixel.value()[1]);
            ASSERT_TRUE(recovered) << recovered.message();
            const double length = std::hypot(ray[0], ray[1], ray[2]);
            for (std::size_t i = 0; i < ray.size(); ++i)
            {
                EXPECT_NEAR(recovered.value()[i], ray[i] / length, 1.0e-11);
            }
        }
    }
}

TEST(PlaCameraColmap, InvertsRationalModelWhenTheLinearEstimateFallsOnItsPole)
{
    const auto camera =
        placamera::parseColmapCameraLine("1 FULL_OPENCV 100 80 50 51 49.5 39.5 0 0 0 0 0 -1 0 0");
    ASSERT_TRUE(camera) << camera.message();
    const auto recovered = placamera::unprojectColmapPixel(camera.value(), 99.0, 39.0);
    ASSERT_TRUE(recovered) << recovered.message();
    const double x = (std::sqrt(5.0) - 1.0) * 0.5;
    const double length = std::hypot(x, 1.0);
    EXPECT_NEAR(recovered.value()[0], x / length, 1.0e-11);
    EXPECT_NEAR(recovered.value()[2], 1.0 / length, 1.0e-11);
    EXPECT_EQ(placamera::projectColmapNormalized(camera.value(), 1.0, 0.0).errorCode(),
              placamera::CameraErrorCode::OutsideModelDomain);
}

TEST(PlaCameraColmap, SelectsTheRationalBranchConnectedToTheOpticalAxis)
{
    const auto camera =
        placamera::parseColmapCameraLine("1 FULL_OPENCV 100 80 50 51 49.5 39.5 0 -0.1 0 0 0 -1 0 0");
    ASSERT_TRUE(camera) << camera.message();
    const auto recovered = placamera::unprojectColmapPixel(camera.value(), 199.0, 39.0);
    ASSERT_TRUE(recovered) << recovered.message();
    EXPECT_NEAR(recovered.value()[0], 0.6496733489592926, 1.0e-11);
    EXPECT_NEAR(recovered.value()[2], 0.7602134829454271, 1.0e-11);
}

TEST(PlaCameraColmap, SelectsTheIncreasingBranchOfARadialFisheye)
{
    const auto camera =
        placamera::parseColmapCameraLine("1 RADIAL_FISHEYE 1000 800 50 49.5 39.5 5 -3");
    ASSERT_TRUE(camera) << camera.message();
    const auto recovered = placamera::unprojectColmapPixel(camera.value(), 124.0, 39.0);
    ASSERT_TRUE(recovered) << recovered.message();
    EXPECT_NEAR(recovered.value()[0], 0.5744068348337068, 1.0e-11);
    EXPECT_NEAR(recovered.value()[2], 0.8185699653031027, 1.0e-11);
}

TEST(PlaCameraColmap, ResolvesRadialFisheyeAnglesCloseToTheOpticalAxis)
{
    const char* rows[] = {
        "1 SIMPLE_RADIAL_FISHEYE 100 80 1 0.5 0.5 -0.03",
        "2 RADIAL_FISHEYE 100 80 1 0.5 0.5 0.06 -0.01",
        "3 OPENCV_FISHEYE 100 80 1 1 0.5 0.5 0.07 -0.01 0.012 -0.003",
    };
    for (const auto* row : rows)
    {
        SCOPED_TRACE(row);
        const auto camera = placamera::parseColmapCameraLine(row);
        ASSERT_TRUE(camera) << camera.message();
        const auto recovered = placamera::unprojectColmapPixel(camera.value(), 1.0e-30, 0.0);
        ASSERT_TRUE(recovered) << recovered.message();
        EXPECT_DOUBLE_EQ(recovered.value()[0], 1.0e-30);
    }
}

TEST(PlaCameraColmap, InvertsFiniteFisheyeCoordinatesWhenTheTrialSlopeOverflows)
{
    const placamera::ColmapCamera camera{"SIMPLE_RADIAL_FISHEYE", 100, 80, {1.0, 0.5, 0.5, 1.0e308}};
    // At theta = 0.5 the cubic term is finite, even though the slope at pi/4 overflows.
    const auto recovered = placamera::unprojectColmapPixel(camera, 1.25e307, 0.0);
    ASSERT_TRUE(recovered) << recovered.message();
    EXPECT_NEAR(std::atan2(recovered.value()[0], recovered.value()[2]), 0.5, 1.0e-14);
}

TEST(PlaCameraColmap, ResolvesAnglesJustInsideTheFirstFisheyeFoldAndRejectsLaterBranches)
{
    // r(theta) = theta * (1 - theta^2)^2 peaks at theta = 1/sqrt(5), then rises again past 1.
    const auto camera = placamera::parseColmapCameraLine("1 RADIAL_FISHEYE 100 80 1 0.5 0.5 -2 1");
    ASSERT_TRUE(camera) << camera.message();
    const auto projector = placamera::ColmapProjector::create(camera.value());
    ASSERT_TRUE(projector) << projector.message();
    const auto recovered = projector.value().unproject(0.2862167011189731, 0.0);
    ASSERT_TRUE(recovered) << recovered.message();
    EXPECT_NEAR(std::atan2(recovered.value()[0], recovered.value()[2]), 0.4472128478426885, 1.0e-10);
    EXPECT_EQ(projector.value().unproject(0.2862167011209731, 0.0).errorCode(),
              placamera::CameraErrorCode::OutsideModelDomain);
}

TEST(PlaCameraColmap, HandlesDivisionHorizonAndRejectsOutOfDomainAndNonfiniteInputs)
{
    const auto division = placamera::parseColmapCameraLine("1 DIVISION 100 80 50 51 49.5 39.5 -0.25");
    ASSERT_TRUE(division) << division.message();
    const auto projector = placamera::ColmapProjector::create(division.value());
    ASSERT_TRUE(projector) << projector.message();
    const auto horizon = projector.value().unproject(149.0, 39.0);
    ASSERT_TRUE(horizon) << horizon.message();
    EXPECT_DOUBLE_EQ(horizon.value()[0], 1.0);
    EXPECT_DOUBLE_EQ(horizon.value()[1], 0.0);
    EXPECT_DOUBLE_EQ(horizon.value()[2], 0.0);
    const auto reprojected = projector.value().projectRay(horizon.value());
    ASSERT_TRUE(reprojected) << reprojected.message();
    EXPECT_DOUBLE_EQ(reprojected.value()[0], 149.0);
    EXPECT_DOUBLE_EQ(reprojected.value()[1], 39.0);

    const auto positive = placamera::parseColmapCameraLine("2 SIMPLE_DIVISION 100 80 50 49.5 39.5 0.25");
    ASSERT_TRUE(positive) << positive.message();
    EXPECT_EQ(placamera::projectColmapNormalized(positive.value(), 1.1, 0.0).errorCode(),
              placamera::CameraErrorCode::OutsideModelDomain);
    EXPECT_EQ(placamera::unprojectColmapPixel(positive.value(), 150.0, 39.0).errorCode(),
              placamera::CameraErrorCode::OutsideModelDomain);

    const auto fisheye = placamera::parseColmapCameraLine("3 OPENCV_FISHEYE 100 80 50 51 49.5 39.5 0 0 0 0");
    ASSERT_TRUE(fisheye) << fisheye.message();
    EXPECT_EQ(placamera::unprojectColmapPixel(fisheye.value(), 140.0, 39.0).errorCode(),
              placamera::CameraErrorCode::OutsideModelDomain);
    EXPECT_EQ(projector.value().projectRay({0.0, 0.0, 0.0}).errorCode(), placamera::CameraErrorCode::InvalidArgument);
    EXPECT_EQ(projector.value().unproject(49.0, std::numeric_limits<double>::infinity()).errorCode(),
              placamera::CameraErrorCode::InvalidArgument);
}
