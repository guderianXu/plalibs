#include <placamera/frame_numeric_state.h>
#include <placamera/tsai.h>
#include "result_assertions.h"

#include <cmath>
#include <fstream>
#include <sstream>
#include <string_view>

namespace
{
    using namespace placamera;

    // Reference rays at the lower left pixel centre include the measured mounting axes.
    struct Reference
    {
        const char* filename;
        FrameProjectionModel projection;
        Vector3 ray;
    };

    constexpr Reference EquidistantFisheye01{
        "physical_equidistant_fisheye_01.tsai", FrameProjectionModel::EquidistantFisheye,
        {-0.72943744610611783, -0.64483920295489583, 0.22826172379678375}};
    constexpr Reference EquidistantFisheye02{
        "physical_equidistant_fisheye_02.tsai", FrameProjectionModel::EquidistantFisheye,
        {-0.7260930984813283, -0.64404756310298483, 0.24081434508536001}};
    constexpr Reference Pinhole01{
        "physical_pinhole_01.tsai", FrameProjectionModel::Perspective,
        {-0.65031748479265816, 0.38330234399462643, 0.65587078152725775}};
    constexpr Reference Pinhole02{
        "physical_pinhole_02.tsai", FrameProjectionModel::Perspective,
        {-0.65119922948644182, -0.65335991207730726, 0.38608339618092591}};
    constexpr Reference Cameras[] = {EquidistantFisheye01, EquidistantFisheye02, Pinhole01, Pinhole02};

    std::filesystem::path fixture(const char* filename)
    {
        return std::filesystem::path(PLACAMERA_TSAI_FIXTURE_DIR) / filename;
    }

    FramePinholeModel bindCamera(const TsaiFramePinhole& geometry)
    {
        return FramePinholeModel::create(
            CameraInstanceId("camera"), ImageId("image"), geometry.definition, {2048, 2048}, geometry.pose);
    }

    PT_TEST(PhysicalTsai, MatchesReferenceRaysAndProjectionsBeforeAndAfterExport)
    {
        for (const auto& [filename, projection, ray] : Cameras)
        {
            PT_SCOPED_TRACE(filename);
            auto parsed = loadTsaiFramePinhole(fixture(filename), CameraDefinitionId("input"), FrameId("world"));
            PLACAMERA_ASSERT_OK(parsed);
            for (int pass = 0; pass < 2; ++pass)
            {
                const auto& definition = *parsed.value().definition;
                PT_EXPECT_EQ(definition.projectionModel(), projection);
                const auto camera = bindCamera(parsed.value());
                const auto state = FramePinholeNumericState::fromModel(camera);
                const auto locus = camera.imageToImagingLocus({0.5, 2047.5});
                PLACAMERA_ASSERT_OK(locus);
                for (int i = 0; i < 3; ++i)
                    PT_EXPECT_NEAR(locus.value().direction[i], ray[i], 2e-14);
                const auto pixel = state.groundToImage({FrameId("world"), ray});
                PLACAMERA_ASSERT_OK(pixel);
                PT_EXPECT_NEAR(pixel.value().image.sample, 0.5, 1e-9);
                PT_EXPECT_NEAR(pixel.value().image.line, 2047.5, 1e-9);
                if (pass == 0)
                {
                    std::stringstream stream;
                    PT_ASSERT_TRUE(writeTsaiFramePinhole(stream, parsed.value()));
                    const auto header = projection == FrameProjectionModel::Perspective
                        ? "VERSION_4\nPINHOLE\n" : "VERSION_4\nEQUIDISTANT_FISHEYE\n";
                    PT_EXPECT_TRUE(stream.str().starts_with(header));
                    PT_EXPECT_NE(stream.str().find("\nBrownConradyAffine\n"), std::string::npos);
                    PT_EXPECT_EQ(stream.str().find("sat_sim_"), std::string::npos);
                    PT_EXPECT_EQ(definition.pixelConvention(), PixelConvention::PixelCorner);
                    PT_EXPECT_NEAR(definition.intrinsics().pixelPitch, 0.0055, 1e-16);
                    parsed = readTsaiFramePinhole(stream, CameraDefinitionId("copy"), FrameId("world"));
                    PLACAMERA_ASSERT_OK(parsed);
                }
            }
        }
    }

    PT_TEST(PhysicalTsai, ChecksDerivativesAndFrontHemisphere)
    {
        for (const auto& [filename, projection, ray] : Cameras)
        {
            PT_SCOPED_TRACE(filename);
            const auto parsed = loadTsaiFramePinhole(fixture(filename), CameraDefinitionId("input"), FrameId("world"));
            PT_ASSERT_TRUE(parsed);
            const auto camera = bindCamera(parsed.value());
            const GroundCoordinate ground{FrameId("world"), ray};
            const auto jac = camera.groundToImageJacobian(ground);
            PT_ASSERT_TRUE(jac);
            const double h = 1e-6;
            for (int axis = 0; axis < 3; ++axis)
            {
                auto plus = ground, minus = ground;
                plus.position[axis] += h;
                minus.position[axis] -= h;
                const auto a = camera.groundToImage(plus);
                const auto b = camera.groundToImage(minus);
                PT_ASSERT_TRUE(a && b);
                PT_EXPECT_NEAR(jac.value().ground[0][axis], (a.value().image.sample - b.value().image.sample)/(2*h), 2e-6);
                PT_EXPECT_NEAR(jac.value().ground[1][axis], (a.value().image.line - b.value().image.line)/(2*h), 2e-6);
            }
            if (projection == FrameProjectionModel::EquidistantFisheye)
            {
                PT_EXPECT_FALSE(camera.imageToImagingLocus({3300, 1024}));
                PT_EXPECT_FALSE(camera.groundToImage({FrameId("world"), {1, 0, -0.1}}));
            }
        }
    }

    PT_TEST(PhysicalTsai, ReportsFailureWhenNewtonBudgetIsExhausted)
    {
        const auto parsed = loadTsaiFramePinhole(
            fixture(EquidistantFisheye02.filename), CameraDefinitionId("input"), FrameId("world"));
        PT_ASSERT_TRUE(parsed);
        const auto model = bindCamera(parsed.value());
        const EvaluationOptions options{.maximumIterations = 1};
        const GroundCoordinate ground{FrameId("world"), EquidistantFisheye02.ray};
        PT_EXPECT_EQ(model.groundToImage(ground, options).errorCode(), CameraErrorCode::NonConvergence);
        PT_EXPECT_EQ(model.groundToImageAtLine(ground, 2047.5, options).errorCode(), CameraErrorCode::NonConvergence);
    }

    PT_TEST(PhysicalTsai, PureAffineTermsUseThePolynomialInput)
    {
        for (const auto direction : {DistortionDirection::IdealToObserved, DistortionDirection::ObservedToIdeal})
        {
            FrameCalibration c;
            c.f = 1000;
            c.affineX = 0.02;
            c.affineY = -0.01;
            c.direction = direction;
            const FrameId frame("world");
            const auto definition = FramePinholeDefinition::create(
                CameraDefinitionId("affine"), c, PixelConvention::PixelCorner, frame);
            const auto camera = bindCamera({definition, Pose::create(frame, {}, {1,0,0,0,1,0,0,0,1})});
            const bool direct = direction == DistortionDirection::IdealToObserved;
            const auto image = camera.groundToImage({frame, {direct ? 0.3 : 0.305, 0.1, 1}});
            PT_ASSERT_TRUE(image);
            PT_EXPECT_NEAR(image.value().image.sample, direct ? 305 : 300, 1e-10);
            const auto ideal = definition->undistortPixel(image.value().image);
            PT_ASSERT_TRUE(ideal);
            PT_EXPECT_NEAR(ideal.value()[0], direct ? 0.3 : 0.305, 1e-12);
        }
    }

    PT_TEST(PhysicalTsai, ConvertsLegacyCalibrationWithNominalPixelFocalLength)
    {
        for (const int model : {1, 2})
        {
            std::ostringstream text;
            text << "VERSION_3\nfu = 850\nfv = 850\ncu = 500\ncv = 400\n"
                 << "C = 1 2 3\nR = 1 0 0 0 1 0 0 0 1\npitch = 1\nTSAI\n"
                 << "k1 = 0.001\nk2 = 0\nk3 = 0\np1 = 0.001\np2 = -0.001\n"
                 << "sat_sim_ap1 = 0.002\nsat_sim_ap2 = -0.003\nsat_sim_distortion_model = " << model
                 << "\nsat_sim_focal_length_mm = 10\nsat_sim_pixel_size_mm = 0.01\n"
                 << "sat_sim_principal_x_mm = 0.03\nsat_sim_principal_y_mm = -0.02\n";
            std::istringstream legacy(text.str());
            const auto old = readTsaiFramePinhole(legacy, CameraDefinitionId("legacy"), FrameId("world"));
            PLACAMERA_ASSERT_OK(old);
            std::stringstream stream;
            PLACAMERA_ASSERT_OK(writeTsaiFramePinhole(stream, old.value()));
            PT_EXPECT_NE(stream.str().find("\nfu = 10\nfv = 10\ncu = 5\ncv = 4\n"), std::string::npos);
            PT_EXPECT_EQ(stream.str().find("sat_sim_"), std::string::npos);
            const auto current = readTsaiFramePinhole(stream, CameraDefinitionId("new"), FrameId("world"));
            PLACAMERA_ASSERT_OK(current);
            const auto& def = *current.value().definition;
            PT_EXPECT_EQ(def.projectionModel(), model == 1 ? FrameProjectionModel::Perspective
                                                           : FrameProjectionModel::EquidistantFisheye);
            PT_EXPECT_EQ(current.value().pose.center, old.value().pose.center);
            const auto c = def.calibration();
            PT_EXPECT_NEAR(c.f, 1000, 1e-12);
            PT_EXPECT_NEAR(c.cx, 503, 1e-12);
            PT_EXPECT_NEAR(c.cy, 402, 1e-12);
            PT_EXPECT_NEAR(c.affineX, 0.002, 1e-15);
            PT_EXPECT_NEAR(c.affineY, 0.003, 1e-15);
            const auto a = def.undistortPixel({70.5, 200.5});
            const auto b = old.value().definition->undistortPixel({70.5, 200.5});
            PLACAMERA_ASSERT_OK(a);
            PLACAMERA_ASSERT_OK(b);
            for (int i = 0; i < 2; ++i)
                PT_EXPECT_NEAR(a.value()[i], b.value()[i], 1e-14);

            std::stringstream compatible;
            PLACAMERA_ASSERT_OK(writeTsaiFramePinhole(compatible, current.value(), TsaiAffineFormat::LegacyExtensions));
            PT_EXPECT_NE(compatible.str().find("\npitch = 1\nTSAI\n"), std::string::npos);
            PT_EXPECT_NE(compatible.str().find("sat_sim_distortion_model = " + std::to_string(model)), std::string::npos);
            const auto restored = readTsaiFramePinhole(compatible, CameraDefinitionId("copy"), FrameId("world"));
            PLACAMERA_ASSERT_OK(restored);
            PT_EXPECT_EQ(restored.value().definition->projectionModel(), def.projectionModel());
            const auto plane = restored.value().definition->undistortPixel({70.5, 200.5});
            PLACAMERA_ASSERT_OK(plane);
            for (int i = 0; i < 2; ++i)
                PT_EXPECT_NEAR(plane.value()[i], b.value()[i], 1e-14);

            for (const std::string key : {"sat_sim_ap1", "sat_sim_pixel_size_mm", "sat_sim_distortion_model",
                                          "sat_sim_principal_x_mm", "TSAI"})
            {
                auto record = text.str();
                const auto start = record.find(key);
                PT_ASSERT_NE(start, std::string::npos);
                record.erase(start, record.find('\n', start) - start + 1);
                std::istringstream invalid(record);
                PT_EXPECT_FALSE(readTsaiFramePinhole(invalid, CameraDefinitionId("bad"), FrameId("world")));
            }
        }
    }

    PT_TEST(PhysicalTsai, PreservesProjectionAndPrincipalPointWithZeroCoefficients)
    {
        for (const auto projection : {"PINHOLE", "EQUIDISTANT_FISHEYE"})
        {
            std::istringstream input(std::string("VERSION_4\n") + projection +
                "\nfu = 10\nfv = 10\ncu = 5\ncv = 4\nC = 0 0 0\nR = 1 0 0 0 1 0 0 0 1\n"
                "pitch = 0.01\nBrownConradyAffine\nxp = 0.03\nyp = -0.02\n"
                "k1 = 0\nk2 = 0\nk3 = 0\np1 = 0\np2 = 0\nap1 = 0\nap2 = 0\n");
            const auto parsed = readTsaiFramePinhole(input, CameraDefinitionId("zero"), FrameId("world"));
            PLACAMERA_ASSERT_OK(parsed);
            const auto camera = bindCamera(parsed.value());
            const auto ray = camera.imageToImagingLocus({1003, 402});
            PLACAMERA_ASSERT_OK(ray);
            const double theta = std::string_view(projection) == "PINHOLE" ? std::atan(0.5) : 0.5;
            PT_EXPECT_NEAR(ray.value().direction[0], std::sin(theta), 1e-14);
            PT_EXPECT_NEAR(ray.value().direction[1], 0, 1e-14);
            PT_EXPECT_NEAR(ray.value().direction[2], std::cos(theta), 1e-14);
        }
    }

    PT_TEST(PhysicalTsai, RejectsPartialOrAmbiguousCalibration)
    {
        std::ifstream input(fixture(EquidistantFisheye01.filename));
        PT_ASSERT_TRUE(input);
        std::ostringstream text;
        text << input.rdbuf();
        for (const std::string key : {"VERSION_4", "EQUIDISTANT_FISHEYE", "pitch", "BrownConradyAffine",
                                      "xp", "yp", "k1", "k2", "k3", "p1 =", "p2 =", "ap1", "ap2"})
        {
            auto record = text.str();
            const auto start = record.find(key);
            PT_ASSERT_NE(start, std::string::npos);
            record.erase(start, record.find('\n', start) - start + 1);
            std::istringstream invalid(record);
            PT_SCOPED_TRACE(key);
            PT_EXPECT_FALSE(readTsaiFramePinhole(invalid, CameraDefinitionId("bad"), FrameId("world")));
        }
        for (const auto field : {"fv = 1", "pitch = 0", "ap1 = nan", "u_direction = 0 1 0"})
        {
            auto record = text.str();
            const auto start = record.find(std::string(field).substr(0, std::string(field).find('=')));
            PT_ASSERT_NE(start, std::string::npos);
            record.replace(start, record.find('\n', start) - start, field);
            std::istringstream invalid(record);
            PT_SCOPED_TRACE(field);
            PT_EXPECT_FALSE(readTsaiFramePinhole(invalid, CameraDefinitionId("bad"), FrameId("world")));
        }
        for (const auto extra : {"sat_sim_ap1 = 0", "sat_sim_distortion_model = 0", "k1 = nan", "NULL",
                                 "phi = 0", "ap1 = 0", "p3 = 0", "PINHOLE", "BrownConrady", "TSAI"})
        {
            std::istringstream invalid(text.str() + extra + "\n");
            PT_SCOPED_TRACE(extra);
            PT_EXPECT_FALSE(readTsaiFramePinhole(invalid, CameraDefinitionId("bad"), FrameId("world")));
        }
    }
}
