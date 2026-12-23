#include <placamera/project_import.h>

#include "result_assertions.h"

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace
{

    struct TestFiles
    {
        explicit TestFiles(std::string name) : path(std::filesystem::path(PLACAMERA_TEST_TMP_ROOT) / name)
        {
            std::filesystem::remove_all(path);
            std::filesystem::create_directories(path);
        }

        ~TestFiles()
        {
            std::filesystem::remove_all(path);
        }

        void write(const std::string& name, const std::string& content) const
        {
            std::ofstream output(path / name, std::ios::binary);
            output << content;
            if (!output)
            {
                throw std::runtime_error("test file write failed");
            }
        }

        std::filesystem::path path;
    };

    PT_TEST(PlaCameraProjectImport, ColmapRetainsExactFisheyeModelAndPose)
    {
        TestFiles files("project_import_colmap");
        files.write("cameras.txt", "# cameras\n3 OPENCV_FISHEYE 800 600 500 501 400 300 0.1 0.02 0 0\n");
        files.write("images.txt", "# images\n7 1 0 0 0 1 2 3 3 image.jpg\n\n");

        const auto imported_result = placamera::importCameraProject(files.path);
        PLACAMERA_ASSERT_OK(imported_result);
        const auto& imported = imported_result.value();
        PT_EXPECT_EQ(imported.format, placamera::CameraProjectFormat::ColmapText);
        PT_ASSERT_EQ(imported.cameras.size(), 1u);
        PT_EXPECT_TRUE(imported.references.empty());
        PT_EXPECT_EQ(imported.cameras[0].imageName, "image.jpg");
        PT_EXPECT_DOUBLE_EQ(imported.cameras[0].center[0], -1.0);
        PT_EXPECT_DOUBLE_EQ(imported.cameras[0].calibration.intrinsicMatrix[2], 399.5);
        PT_ASSERT_TRUE(imported.cameras[0].sourceColmapCamera.has_value());
        PT_EXPECT_EQ(imported.cameras[0].sourceColmapCamera->model, "OPENCV_FISHEYE");
        PT_EXPECT_EQ(imported.cameras[0].sourceColmapCamera->width, 800);
        PT_EXPECT_EQ(imported.cameras[0].sourceImageId, 7);
        const auto geometry = placamera::makeCentralCameraGeometry(
            imported.cameras[0], placamera::CameraDefinitionId("colmap-fisheye"), placamera::FrameId("world"));
        PLACAMERA_ASSERT_OK(geometry);
        PT_EXPECT_EQ(geometry.value().definition->projectionModel(), placamera::FrameProjectionModel::Fisheye);
        PT_EXPECT_DOUBLE_EQ(geometry.value().definition->distortion().radialK2, 0.02);
    }

    PT_TEST(PlaCameraProjectImport, ColmapPromotesExtendedUnifiedWithoutDroppingItsShape)
    {
        TestFiles files("project_import_colmap_eucm");
        files.write("cameras.txt", "3 EUCM 800 600 500 501 400 300 0.7 1.2\n");
        files.write("images.txt", "7 1 0 0 0 0 0 0 3 image.jpg\n\n");

        const auto project = placamera::importCameraProject(files.path);
        PLACAMERA_ASSERT_OK(project);
        PT_ASSERT_EQ(project.value().cameras.size(), 1u);
        const auto geometry = placamera::makeCentralCameraGeometry(
            project.value().cameras[0], placamera::CameraDefinitionId("colmap-eucm"), placamera::FrameId("world"));
        PLACAMERA_ASSERT_OK(geometry);
        PT_EXPECT_EQ(geometry.value().definition->projectionModel(), placamera::FrameProjectionModel::ExtendedUnified);
        PT_EXPECT_DOUBLE_EQ(geometry.value().definition->intrinsics().projection.alpha, 0.7);
        PT_EXPECT_DOUBLE_EQ(geometry.value().definition->intrinsics().projection.beta, 1.2);
        const auto model = placamera::CentralCameraModel::create(placamera::CameraInstanceId("colmap-eucm-instance"),
                                                                 placamera::ImageId("colmap-eucm-image"),
                                                                 geometry.value().definition,
                                                                 {800, 600},
                                                                 geometry.value().pose);
        PT_EXPECT_EQ(model.groundToImage({placamera::FrameId("world"), {1.0, 0.0, -0.25}}).errorCode(),
                  placamera::CameraErrorCode::OutsideModelDomain);
        PT_EXPECT_EQ(model.imageToImagingLocus({1064.5, 299.5}).errorCode(),
                  placamera::CameraErrorCode::OutsideModelDomain);
    }

    PT_TEST(PlaCameraProjectImport, ColmapPromotesFovAndBothDivisionVariantsLosslessly)
    {
        using namespace placamera;
        TestFiles files("project_import_colmap_radial");
        files.write("cameras.txt", "1 FOV 800 600 500 501 400 300 -0.75\n"
                                   "2 DIVISION 800 600 500 501 400 300 0.2\n"
                                   "3 SIMPLE_DIVISION 800 600 510 400 300 -0.125\n");
        files.write("images.txt", "1 1 0 0 0 0 0 0 1 a.jpg\n\n"
                                  "2 1 0 0 0 0 0 0 2 b.jpg\n\n"
                                  "3 1 0 0 0 0 0 0 3 c.jpg\n\n");
        const auto project = importCameraProject(files.path);
        PLACAMERA_ASSERT_OK(project);
        PT_ASSERT_EQ(project.value().cameras.size(), 3U);
        for (const auto& camera : project.value().cameras)
        {
            PT_ASSERT_TRUE(camera.sourceColmapCamera);
            const auto& original = *camera.sourceColmapCamera;
            PT_SCOPED_TRACE(original.model);
            PT_ASSERT_TRUE(camera.compatibility.isExactlyRepresentable());
            const auto geometry = makeCentralCameraGeometry(camera, CameraDefinitionId("radial"), FrameId("world"));
            PLACAMERA_ASSERT_OK(geometry);
            const auto& definition = geometry.value().definition;
            const bool fov = original.model == "FOV";
            PT_EXPECT_EQ(definition->projectionModel(), fov ? FrameProjectionModel::Fov : FrameProjectionModel::Division);
            const auto& shape = definition->intrinsics().projection;
            PT_EXPECT_EQ(fov ? shape.omega : shape.lambda, original.parameters.back());
            const auto model = CentralCameraModel::create(
                CameraInstanceId("instance"), ImageId("image"), definition, {800, 600}, geometry.value().pose);
            const auto pixel = projectColmapNormalized(original, 0.4, -0.25);
            PLACAMERA_ASSERT_OK(pixel);
            const auto projected = model.groundToImage({FrameId("world"), {0.4, -0.25, 1.0}});
            PLACAMERA_ASSERT_OK(projected);
            PT_EXPECT_NEAR(projected.value().image.sample, pixel.value()[0], 1.0e-10);
            PT_EXPECT_NEAR(projected.value().image.line, pixel.value()[1], 1.0e-10);
            const auto ray = model.imageToImagingLocus({pixel.value()[0], pixel.value()[1]});
            PLACAMERA_ASSERT_OK(ray);
            const auto& direction = ray.value().direction;
            PT_EXPECT_NEAR(direction[0] / direction[2], 0.4, 1.0e-12);
            PT_EXPECT_NEAR(direction[1] / direction[2], -0.25, 1.0e-12);
        }
    }

    PT_TEST(PlaCameraProjectImport, ColmapPublishesExactBrownDistortionWhenRepresentable)
    {
        TestFiles files("project_import_colmap_brown");
        files.write("cameras.txt", "3 OPENCV 800 600 500 501 400 300 0.1 -0.02 0.003 -0.004\n");
        files.write("images.txt", "7 1 0 0 0 1 2 3 3 image.jpg\n\n");

        const auto imported_result = placamera::importCameraProject(files.path);
        PLACAMERA_ASSERT_OK(imported_result);
        const auto& imported = imported_result.value();
        PT_ASSERT_EQ(imported.cameras.size(), 1u);
        PT_EXPECT_TRUE(imported.cameras[0].compatibility.isExactlyRepresentable());
        const auto& distortion = imported.cameras[0].calibration.distortion;
        PT_EXPECT_DOUBLE_EQ(distortion.radialK1, 0.1);
        PT_EXPECT_DOUBLE_EQ(distortion.radialK2, -0.02);
        PT_EXPECT_DOUBLE_EQ(distortion.tangentialP1, 0.003);
        PT_EXPECT_DOUBLE_EQ(distortion.tangentialP2, -0.004);
    }

    PT_TEST(PlaCameraProjectImport, ColmapPromotedFisheyeUsesTheSameInverseBranch)
    {
        TestFiles files("project_import_colmap_fold");
        files.write("cameras.txt", "3 RADIAL_FISHEYE 1000 800 50 49.5 39.5 5 -3\n");
        files.write("images.txt", "7 1 0 0 0 0 0 0 3 image.jpg\n\n");

        const auto project = placamera::importCameraProject(files.path);
        PLACAMERA_ASSERT_OK(project);
        PT_ASSERT_EQ(project.value().cameras.size(), 1u);
        const auto geometry = placamera::makeCentralCameraGeometry(
            project.value().cameras[0], placamera::CameraDefinitionId("colmap-fold"), placamera::FrameId("world"));
        PLACAMERA_ASSERT_OK(geometry);
        const auto model = placamera::CentralCameraModel::create(placamera::CameraInstanceId("colmap-fold-instance"),
                                                                 placamera::ImageId("colmap-fold-image"),
                                                                 geometry.value().definition,
                                                                 {1000, 800},
                                                                 geometry.value().pose);
        const auto recovered = model.imageToImagingLocus({124.0, 39.0});
        PLACAMERA_ASSERT_OK(recovered);
        PT_EXPECT_NEAR(recovered.value().direction[0], 0.5744068348337068, 1.0e-11);
        PT_EXPECT_NEAR(recovered.value().direction[2], 0.8185699653031027, 1.0e-11);
    }

    PT_TEST(PlaCameraProjectImport, MetashapeReferenceRemainsUnresolved)
    {
        TestFiles files("project_import_reference");
        files.write("Cameras.txt",
                    "\xEF\xBB\xBF# file\tWGS84_lat\tWGS84_lon\tWGS84_H\troll\tpitch\tyaw\t"
                    "time\tStd Dev n (m)\tStd Dev e (m)\tStd Dev u (m)\tStd Dev Hz (m)\n"
                    "image.jpg\t59\t31\t225\t1\t2\t3\ttime\t0.1\t0.2\t0.3\t0.4\n");
        files.write("GNSS_offset.txt", "Z=-0.03\nX=0.36\nY=-0.18\n");

        const auto imported_result =
            placamera::importCameraProject(files.path / "Cameras.txt",
                                           placamera::CameraProjectFormat::MetashapeReferenceText,
                                           files.path / "GNSS_offset.txt");
        PLACAMERA_ASSERT_OK(imported_result);
        const auto& imported = imported_result.value();
        PT_EXPECT_TRUE(imported.cameras.empty());
        PT_ASSERT_EQ(imported.references.size(), 1u);
        PT_EXPECT_DOUBLE_EQ(imported.references[0].latitudeDegrees, 59.0);
        PT_EXPECT_DOUBLE_EQ(imported.references[0].yawDegrees, 3.0);
        PT_ASSERT_TRUE(imported.leverArm.has_value());
        PT_EXPECT_DOUBLE_EQ(imported.leverArm->xMeters, 0.36);
    }

    PT_TEST(PlaCameraProjectImport, MiddleburyFileReturnsGeometry)
    {
        TestFiles files("project_import_middlebury");
        files.write("scene_par.txt", "1\nimage.png 120 0 40 0 130 50 0 0 1 0 -1 0 1 0 0 0 0 1 2 -3 4\n");
        const auto imported_result = placamera::importCameraProject(files.path);
        PLACAMERA_ASSERT_OK(imported_result);
        const auto& imported = imported_result.value();
        PT_ASSERT_EQ(imported.cameras.size(), 1u);
        PT_EXPECT_EQ(imported.cameras[0].imageName, "image.png");
        PT_EXPECT_FALSE(imported.cameras[0].sourceColmapCamera.has_value());
        PT_EXPECT_FALSE(imported.cameras[0].sourceImageId.has_value());
    }

    PT_TEST(PlaCameraProjectImport, AutoDoesNotTreatArbitraryFileAsMiddlebury)
    {
        TestFiles files("project_import_auto_unknown");
        files.write("camera.bin", "1\nimage.png 120 0 40 0 130 50 0 0 1 0 -1 0 1 0 0 0 0 1 2 -3 4\n");

        const auto imported_result = placamera::importCameraProject(files.path / "camera.bin");
        PT_EXPECT_FALSE(imported_result);
    }

    PT_TEST(PlaCameraProjectImport, EpflFileUsesImageNameFromFilename)
    {
        TestFiles files("project_import_epfl");
        files.write("frame.jpg.camera",
                    "100 0 50\n0 101 60\n0 0 1\n0 0 0\n"
                    "1 0 0\n0 1 0\n0 0 1\n3 4 5\n");
        const auto imported_result = placamera::importCameraProject(files.path);
        PLACAMERA_ASSERT_OK(imported_result);
        const auto& imported = imported_result.value();
        PT_EXPECT_EQ(imported.format, placamera::CameraProjectFormat::EpflCamera);
        PT_ASSERT_EQ(imported.cameras.size(), 1u);
        PT_EXPECT_EQ(imported.cameras[0].imageName, "frame.jpg");
        PT_EXPECT_DOUBLE_EQ(imported.cameras[0].center[2], 5.0);
    }

    PT_TEST(PlaCameraProjectImport, MetashapeDocumentReturnsCalibratedGeometry)
    {
        TestFiles files("project_import_metashape");
        files.write("doc.xml",
                    "<sensor id='3'><resolution width='1000' height='800'/>"
                    "<calibration><f>400</f><cx>10</cx><cy>-5</cy><b1>2</b1><k4>0.0001</k4>"
                    "</calibration></sensor>"
                    "<camera sensor_id='3' label='frame.jpg'>"
                    "<transform>1 0 0 1 0 1 0 2 0 0 1 3 0 0 0 1</transform></camera>");
        const auto imported_result = placamera::importCameraProject(files.path / "doc.xml");
        PLACAMERA_ASSERT_OK(imported_result);
        const auto& imported = imported_result.value();
        PT_EXPECT_EQ(imported.format, placamera::CameraProjectFormat::MetashapeXml);
        PT_ASSERT_EQ(imported.cameras.size(), 1u);
        PT_EXPECT_EQ(imported.cameras[0].imageName, "frame.jpg");
        PT_EXPECT_DOUBLE_EQ(imported.cameras[0].center[1], 2.0);
        PT_ASSERT_TRUE(imported.cameras[0].calibration.metashapeCalibration);
        const auto& calibration = *imported.cameras[0].calibration.metashapeCalibration;
        PT_EXPECT_DOUBLE_EQ(calibration.f, 400.0);
        PT_EXPECT_DOUBLE_EQ(calibration.cx, 510.0);
        PT_EXPECT_DOUBLE_EQ(calibration.cy, 395.0);
        PT_EXPECT_DOUBLE_EQ(calibration.b1, 2.0);
        PT_EXPECT_DOUBLE_EQ(calibration.k4, 0.0001);
        PT_ASSERT_TRUE(calibration.principalPointDecomposition);
        PT_EXPECT_EQ(*calibration.principalPointDecomposition,
                  (placamera::PrincipalPointDecomposition{500.0, 400.0, 10.0, -5.0}));

        const auto geometry = placamera::makeCentralCameraGeometry(
            imported.cameras[0], placamera::CameraDefinitionId("metashape-import"), placamera::FrameId("world"));
        PLACAMERA_ASSERT_OK(geometry);
        PT_EXPECT_EQ(geometry.value().definition->principalPointDecomposition(), calibration.principalPointDecomposition);
    }

} // namespace
