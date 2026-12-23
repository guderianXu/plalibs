#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <source_location>

#include "result_assertions.h"

#include <placamera/isd.h>

namespace
{

    using namespace placamera;

    class TemporaryIsdFile
    {
    public:
        TemporaryIsdFile(const std::string& name, std::string_view contents,
                         std::source_location caller = std::source_location::current())
        {
            std::error_code error;
            const std::filesystem::path directory = std::filesystem::path(PLACAMERA_TEST_TMP_ROOT) /
                                                    "isd-files" / std::to_string(caller.line());
            std::filesystem::create_directories(directory, error);
            if (error)
            {
                return;
            }
            _path = directory / name;
            std::ofstream output(_path, std::ios::binary | std::ios::trunc);
            output << contents;
            _valid = output.good();
        }

        ~TemporaryIsdFile()
        {
            std::error_code error;
            std::filesystem::remove(_path, error);
            std::filesystem::remove(_path.parent_path(), error);
        }

        const std::filesystem::path& path() const
        {
            return _path;
        }

        bool valid() const
        {
            return _valid;
        }

    private:
        std::filesystem::path _path;
        bool _valid = false;
    };

    const char* kSyntheticIsd = R"JSON({
  "image_lines": 100,
  "image_samples": 200,
  "name_platform": "SYNTHETIC ORBITER",
  "name_sensor": "SYNTHETIC LINE SCANNER",
  "name_model": "USGS_ASTRO_LINE_SCANNER_SENSOR_MODEL",
  "interpolation_method": "lagrange",
  "naif_keywords": {"BODY_FRAME_CODE": 31001},
  "line_scan_rate": [[0.5, -0.5, 0.01]],
  "starting_ephemeris_time": 999.5,
  "center_ephemeris_time": 1000.0,
  "body_rotation": {
    "ephemeris_times": [998.0, 1002.0],
    "quaternions": [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
    "constant_rotation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
  },
  "instrument_pointing": {
    "ephemeris_times": [998.0, 1002.0],
    "quaternions": [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
    "constant_rotation": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
  },
  "detector_sample_summing": 1.0,
  "detector_line_summing": 1.0,
  "focal_length_model": {"focal_length": 100.0},
  "detector_center": {"line": 0.0, "sample": 100.0},
  "starting_detector_line": 0.0,
  "starting_detector_sample": 0.0,
  "focal2pixel_lines": [0.0, 100.0, 0.0],
  "focal2pixel_samples": [0.0, 0.0, 100.0],
  "optical_distortion": {"lrolrocnac": {"coefficients": [0.00001]}},
  "instrument_position": {
    "ephemeris_times": [998.0, 1002.0],
    "positions": [[-2.005, 0.0, 0.0], [1.995, 0.0, 0.0]],
    "velocities": [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
  }
})JSON";

    PlanetaryLineScanIsdImport importSynthetic(std::source_location caller = std::source_location::current())
    {
        const TemporaryIsdFile file("synthetic.isd", kSyntheticIsd, caller);
        PT_ASSERT_TRUE(file.valid());
        auto result = importPlanetaryLineScanIsd(file.path(),
                                                 CameraDefinitionId("synthetic-definition"),
                                                 CameraInstanceId("synthetic-instance"),
                                                 ImageId("synthetic-image"));
        PLACAMERA_ASSERT_OK(result);
        return result.takeValue();
    }

} // namespace

PT_TEST(PlanetaryLineScanIsdIO, ImportsRequiredUsgsCsmFields)
{
    auto imported = importSynthetic();
    PT_ASSERT_NE(imported.instance, nullptr);
    PT_EXPECT_EQ(imported.instance->imageSize().lines, 100);
    PT_EXPECT_EQ(imported.instance->imageSize().samples, 200);
    PT_EXPECT_EQ(imported.metadata.modelName, "USGS_ASTRO_LINE_SCANNER_SENSOR_MODEL");
    PT_EXPECT_EQ(imported.metadata.platformName, "SYNTHETIC ORBITER");
    PT_EXPECT_EQ(imported.metadata.interpolationMethod, "lagrange");
    PT_EXPECT_EQ(imported.metadata.targetName, "MOON");
    PT_EXPECT_EQ(imported.instance->groundFrame().value(), "MOON_ME");
    PT_EXPECT_EQ(imported.metadata.bodyFixedFrameCode, 31001);
    PT_EXPECT_DOUBLE_EQ(imported.instance->lineScanDefinition().optics().focalLengthMillimeters, 100.0);
}

PT_TEST(PlanetaryLineScanIsdIO, RejectsUnacknowledgedInterpolationModel)
{
    std::string isd(kSyntheticIsd);
    const std::size_t interpolation = isd.find("\"lagrange\"");
    PT_ASSERT_NE(interpolation, std::string::npos);
    isd.replace(interpolation, std::string("\"lagrange\"").size(), "\"spline\"");
    const TemporaryIsdFile file("unsupported_interpolation.isd", isd);
    PT_ASSERT_TRUE(file.valid());

    const auto imported = importPlanetaryLineScanIsd(
        file.path(), CameraDefinitionId("definition"), CameraInstanceId("instance"), ImageId("image"));
    PT_EXPECT_FALSE(imported);
    PT_SCOPED_TRACE(imported.message());
    PT_EXPECT_NE(imported.message().find("interpolation_method='lagrange'"), std::string::npos);
}

PT_TEST(PlanetaryLineScanIsdIO, PreservesPixelCenterTimingAndDetectorGeometry)
{
    auto imported = importSynthetic();

    const auto first_time = imported.instance->timeForLine(0.5);
    const auto middle_time = imported.instance->timeForLine(50.5);
    PT_ASSERT_TRUE(first_time);
    PT_ASSERT_TRUE(middle_time);
    PT_EXPECT_DOUBLE_EQ(first_time.value().seconds, 999.505);
    PT_EXPECT_DOUBLE_EQ(middle_time.value().seconds, 1000.005);
    const auto line = imported.instance->lineForTime(first_time.value());
    PT_ASSERT_TRUE(line);
    PT_EXPECT_NEAR(line.value(), 0.5, 1.0e-12);

    const auto ray = imported.instance->imageToImagingLocus({110.0, 50.5});
    PLACAMERA_ASSERT_OK(ray);
    PT_EXPECT_NEAR(ray.value().origin.position[0], 0.0, 1.0e-9);
    PT_EXPECT_GT(ray.value().direction[1], 0.0);
    PT_EXPECT_GT(ray.value().direction[2], 0.999);
}

PT_TEST(PlanetaryLineScanIsdIO, ImportsCompleteCalibrationWithoutCollapsingPrincipalPoint)
{
    std::string isd(kSyntheticIsd);
    const std::size_t closing_brace = isd.rfind('}');
    PT_ASSERT_NE(closing_brace, std::string::npos);
    isd.insert(closing_brace,
               R"JSON(,
  "complete_calibration": {
    "f": 980.0,
    "cx": 112.25,
    "cy": 44.5,
    "b1": 3.0,
    "b2": -0.4,
    "k1": 0.01,
    "k2": -0.001,
    "k3": 0.0002,
    "k4": -0.00003,
    "p1": 0.0005,
    "p2": -0.0004,
    "p3": 0.00007,
    "p4": -0.000005,
    "sample_pitch_mm": 0.01,
    "image_center": [100.0, 50.0],
    "cx_offset": 12.25,
    "cy_offset": -5.5
  }
)JSON");
    const auto imported = parsePlanetaryLineScanIsd(isd,
                                                    CameraDefinitionId("complete-definition"),
                                                    CameraInstanceId("complete-instance"),
                                                    ImageId("complete-image"));
    PLACAMERA_ASSERT_OK(imported);
    const LineScanOptics& optics = imported.value().instance->lineScanDefinition().optics();
    PT_ASSERT_TRUE(optics.completeCalibration);
    const MetashapeCalibration& calibration = *optics.completeCalibration;
    PT_EXPECT_DOUBLE_EQ(calibration.f, 980.0);
    PT_EXPECT_DOUBLE_EQ(calibration.cx, 112.25);
    PT_EXPECT_DOUBLE_EQ(calibration.cy, 44.5);
    PT_EXPECT_DOUBLE_EQ(calibration.b1, 3.0);
    PT_EXPECT_DOUBLE_EQ(calibration.b2, -0.4);
    PT_EXPECT_DOUBLE_EQ(calibration.k4, -0.00003);
    PT_EXPECT_DOUBLE_EQ(calibration.p4, -0.000005);
    PT_ASSERT_TRUE(calibration.principalPointDecomposition);
    PT_EXPECT_EQ(*calibration.principalPointDecomposition, (PrincipalPointDecomposition{100.0, 50.0, 12.25, -5.5}));
    PT_EXPECT_DOUBLE_EQ(optics.samplePitchMillimeters, 0.01);
}

PT_TEST(PlanetaryLineScanIsdIO, ProjectsAtLineAndAppliesTypedTrajectoryBias)
{
    auto imported = importSynthetic();
    const GroundCoordinate ground{imported.instance->groundFrame(), {0.0, 0.0, 1000.0}};

    const auto nominal = imported.instance->projectAtLine(ground, 50.5);
    PLACAMERA_ASSERT_OK(nominal);
    PT_EXPECT_NEAR(nominal.value().projection.image.sample, 100.0, 1.0e-10);
    PT_EXPECT_NEAR(nominal.value().lineResidualPixels, 0.0, 1.0e-9);
    PT_ASSERT_TRUE(nominal.value().projection.positiveDepth.has_value());
    PT_EXPECT_NEAR(*nominal.value().projection.positiveDepth, 1000.0, 1.0e-9);

    LineScanTrajectoryBias bias;
    bias.translationMeters = {10.0, 0.0, 0.0};
    const auto biased = imported.instance->projectAtLine(ground, 50.5, bias);
    PLACAMERA_ASSERT_OK(biased);
    PT_EXPECT_NEAR(biased.value().lineResidualPixels, -100.0, 1.0e-8);
}

PT_TEST(PlanetaryLineScanIsdIO, IterativeProjectionFindsAcquisitionLine)
{
    auto imported = importSynthetic();
    const auto projection =
        imported.instance->groundToImage(GroundCoordinate{imported.instance->groundFrame(), {0.0, 0.0, 1000.0}});
    PLACAMERA_ASSERT_OK(projection);
    PT_EXPECT_NEAR(projection.value().image.line, 50.5, 1.0e-8);
    PT_EXPECT_NEAR(projection.value().image.sample, 100.0, 1.0e-8);
    PT_ASSERT_TRUE(projection.value().positiveDepth.has_value());
    PT_EXPECT_NEAR(*projection.value().positiveDepth, 1000.0, 1.0e-9);
    PT_ASSERT_TRUE(projection.value().acquisitionTime.has_value());
    PT_EXPECT_NEAR(projection.value().acquisitionTime->seconds, 1000.005, 1.0e-12);
}

PT_TEST(PlanetaryLineScanIsdIO, OptionalLroFixtureUsesMoonMeTrajectory)
{
#ifndef PLANETARY_TEST_DATA_DIR
    PT_SKIP("PlaScan optional planetary fixture root is not configured");
#else
    const std::filesystem::path fixture = std::filesystem::path(PLANETARY_TEST_DATA_DIR) /
                                          "photogrammetry_benchmarks/isis_lro_lola_lidar/extracted/ISIS3/isis/"
                                          "tests/data/lidarObservationPair/lidarObservationImage1.isd";
    if (!std::filesystem::exists(fixture))
    {
        PT_SKIP("Optional downloaded ISIS LRO fixture is not present");
    }

    const auto imported_result = importPlanetaryLineScanIsd(
        fixture.string(), CameraDefinitionId("lro-definition"), CameraInstanceId("lro-instance"), ImageId("lro-image"));
    PLACAMERA_ASSERT_OK(imported_result);
    const auto& imported = imported_result.value();
    PT_EXPECT_EQ(imported.instance->imageSize().lines, 52224);
    PT_EXPECT_EQ(imported.instance->imageSize().samples, 5064);
    PT_EXPECT_NEAR(imported.metadata.focalLengthMillimeters, 699.62, 1.0e-12);

    constexpr double shotTime = 317845268.6627772;
    constexpr double latitudeDegrees = 60.8347278;
    constexpr double longitudeDegrees = 99.0976484;
    constexpr double radiusMeters = 1735261.573;
    constexpr double pi = 3.14159265358979323846;
    const double latitude = latitudeDegrees * pi / 180.0;
    const double longitude = longitudeDegrees * pi / 180.0;
    const std::array<double, 3> ground{{radiusMeters * std::cos(latitude) * std::cos(longitude),
                                        radiusMeters * std::cos(latitude) * std::sin(longitude),
                                        radiusMeters * std::sin(latitude)}};
    const auto pose = imported.instance->trajectory().poseAt(TimeReference::create(TimeScale::Tdb, shotTime),
                                                             imported.instance->groundFrame());
    PLACAMERA_ASSERT_OK(pose);
    const double range = std::hypot(std::hypot(ground[0] - pose.value().center[0], ground[1] - pose.value().center[1]),
                                    ground[2] - pose.value().center[2]);
    PT_EXPECT_NEAR(range, 56552.95, 0.15);

    const GroundCoordinate target{imported.instance->groundFrame(), ground};
    const auto fixed_line = imported.instance->projectAtLine(target, 18995.176438712828 - 0.5);
    PLACAMERA_ASSERT_OK(fixed_line);
    PT_EXPECT_NEAR(fixed_line.value().lineResidualPixels, 0.0, 20.0);
    PT_EXPECT_NEAR(fixed_line.value().projection.image.sample, 4979.609104416888 - 0.5, 5.0);

    // The approximate ISIS ground coordinate can miss the exact line-scan trace.
    // projectAtLine above still verifies its measured position without requiring a zero residual.
    const auto projected = imported.instance->groundToImage(target);
    if (projected)
    {
        PT_EXPECT_NEAR(projected.value().image.line, 18995.176438712828 - 0.5, 20.0);
        PT_EXPECT_NEAR(projected.value().image.sample, 4979.609104416888 - 0.5, 5.0);
    }
    else
    {
        PT_SCOPED_TRACE(projected.message());
        PT_EXPECT_EQ(projected.errorCode(), CameraErrorCode::NonConvergence);
    }
#endif
}
