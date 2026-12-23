#include <placamera/frame_camera.h>
#include <placamera/linescan_camera.h>
#include <placamera/rpc_camera.h>

#include "result_assertions.h"

#include <array>
#include <limits>
#include <memory>
#include <numbers>
#include <utility>
#include <vector>

namespace
{

    using namespace placamera;

    FramePinholeModel makeFrameModel(FrameProjectionModel projection = FrameProjectionModel::Perspective,
                                    FrameProjectionParameters shape = {},
                                    CameraAcquisitionState acquisition = {})
    {
        FrameIntrinsics intrinsics;
        intrinsics.focalX = 100.0;
        intrinsics.focalY = 100.0;
        intrinsics.principalX = 50.0;
        intrinsics.principalY = 50.0;
        intrinsics.projection = shape;
        const auto definition = FramePinholeDefinition::create(CameraDefinitionId("frame-definition"),
                                                               intrinsics,
                                                               {},
                                                               PixelConvention::PixelCenter,
                                                               FrameId("world"),
                                                               false,
                                                               projection);
        return FramePinholeModel::create(
            CameraInstanceId("frame-instance"),
            ImageId("frame-image"),
            definition,
            ImageSize{100, 100},
            Pose::create(FrameId("world"), {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}),
            std::nullopt,
            acquisition);
    }

    RpcModel makeRpcModel()
    {
        RpcParameters parameters;
        parameters.lineScale = 1.0;
        parameters.sampleScale = 1.0;
        parameters.latitudeScale = 1.0;
        parameters.longitudeScale = 1.0;
        parameters.heightScale = 1.0;
        parameters.lineNumerator[2] = 1.0;
        parameters.lineDenominator[0] = 1.0;
        parameters.sampleNumerator[1] = 1.0;
        parameters.sampleDenominator[0] = 1.0;
        const auto definition =
            RpcDefinition::create(CameraDefinitionId("rpc-definition"), FrameId("ecef"), parameters);
        return RpcModel::create(
            CameraInstanceId("rpc-instance"), ImageId("rpc-image"), definition, ImageSize{100, 100});
    }

    LineScanModel makeLineScanModel()
    {
        LineScanOptics optics;
        optics.focalLengthMillimeters = 10.0;
        optics.samplePitchMillimeters = 0.01;
        const auto definition =
            LineScanDefinition::create(CameraDefinitionId("line-definition"), FrameId("world"), optics);
        const RotationMatrix identity{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        auto trajectory =
            LineScanTrajectory::create({{TimeReference::create(TimeScale::Tdb, 0.0), {0.0, 0.0, 0.0}, identity},
                                        {TimeReference::create(TimeScale::Tdb, 1.0), {0.0, 1.0, 0.0}, identity}});
        return LineScanModel::create(CameraInstanceId("line-instance"),
                                     ImageId("line-image"),
                                     definition,
                                     ImageSize{100, 11},
                                     std::move(trajectory),
                                     LineTiming{0.5, 0.0, 0.1, TimeScale::Tdb, {}});
    }

    PT_TEST(OptimizationContractTest, AppliesFramePoseAndCalibrationUpdatesWithIdentityRules)
    {
        const FramePinholeModel model = makeFrameModel();
        const OptimizationLayout layout = model.optimizationLayout();
        PT_EXPECT_TRUE(layout.isValid());
        PT_EXPECT_EQ(layout.parameterCount(), 15U);
        PT_EXPECT_TRUE(model.capabilities().contains(CapabilityKind::Optimization));

        std::vector<double> pose_delta(15, 0.0);
        pose_delta[3] = 1.0;
        auto pose_update =
            model.withOptimizationUpdate({CameraInstanceId("frame-pose-updated"), std::nullopt, pose_delta});
        PLACAMERA_ASSERT_OK(pose_update);
        const auto* pose_model = dynamic_cast<const FramePinholeModel*>(pose_update.value().get());
        PT_ASSERT_NE(pose_model, nullptr);
        PT_EXPECT_DOUBLE_EQ(pose_model->pose().center[0], 1.0);

        std::vector<double> calibration_delta(15, 0.0);
        calibration_delta[6] = 10.0;
        const auto missing_definition =
            model.withOptimizationUpdate({CameraInstanceId("frame-invalid"), std::nullopt, calibration_delta});
        PT_EXPECT_FALSE(missing_definition);

        auto calibration_update = model.withOptimizationUpdate(
            {CameraInstanceId("frame-calibrated"), CameraDefinitionId("frame-definition-2"), calibration_delta});
        PLACAMERA_ASSERT_OK(calibration_update);
        const auto* calibrated = dynamic_cast<const FramePinholeModel*>(calibration_update.value().get());
        PT_ASSERT_NE(calibrated, nullptr);
        PT_EXPECT_DOUBLE_EQ(calibrated->pinholeDefinition().intrinsics().focalX, 110.0);
        PT_EXPECT_EQ(calibrated->definitionId(), CameraDefinitionId("frame-definition-2"));
    }

    PT_TEST(OptimizationContractTest, AppliesRpcAndLineScanInstanceUpdates)
    {
        const RpcModel rpc = makeRpcModel();
        PT_EXPECT_TRUE(rpc.optimizationLayout().isValid());
        PT_EXPECT_EQ(rpc.optimizationLayout().parameterCount(), 6U);
        auto rpc_update =
            rpc.withOptimizationUpdate({CameraInstanceId("rpc-updated"), std::nullopt, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0}});
        PLACAMERA_ASSERT_OK(rpc_update);
        const auto* updated_rpc = dynamic_cast<const RpcModel*>(rpc_update.value().get());
        PT_ASSERT_NE(updated_rpc, nullptr);
        PT_EXPECT_DOUBLE_EQ(updated_rpc->imageCorrection().sampleOffsetPixels, 1.0);
        PT_EXPECT_DOUBLE_EQ(updated_rpc->imageCorrection().lineLinePixels, 6.0);
        PT_EXPECT_TRUE(updated_rpc->capabilities().contains(CapabilityKind::Optimization));

        const LineScanModel line_scan = makeLineScanModel();
        PT_EXPECT_TRUE(line_scan.optimizationLayout().isValid());
        PT_EXPECT_EQ(line_scan.optimizationLayout().parameterCount(), 7U);
        auto line_update = line_scan.withOptimizationUpdate(
            {CameraInstanceId("line-updated"), std::nullopt, {1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.5}});
        PLACAMERA_ASSERT_OK(line_update);
        const auto* updated_line = dynamic_cast<const LineScanModel*>(line_update.value().get());
        PT_ASSERT_NE(updated_line, nullptr);
        PT_EXPECT_DOUBLE_EQ(updated_line->trajectoryBias().translationMeters[1], 2.0);
        PT_EXPECT_DOUBLE_EQ(updated_line->trajectoryBias().timeOffsetSeconds, 0.5);
    }

    PT_TEST(OptimizationContractTest, SelectsExtendedFrameCalibrationParameters)
    {
        const FramePinholeModel model = makeFrameModel();
        auto selection = FrameOptimizationSelection::none();
        selection.set(FrameOptimizationParameter::F)
            .set(FrameOptimizationParameter::B1)
            .set(FrameOptimizationParameter::B2)
            .set(FrameOptimizationParameter::K4)
            .set(FrameOptimizationParameter::P3)
            .set(FrameOptimizationParameter::P4);
        const OptimizationLayout layout = model.optimizationLayout(selection);
        PT_ASSERT_TRUE(layout.isValid());
        PT_ASSERT_EQ(layout.parameterCount(), 6U);
        PT_EXPECT_EQ(layout.blocks[0].name, "calibration.f");
        PT_EXPECT_EQ(layout.blocks[5].name, "calibration.p4");

        const std::vector<double> delta{10.0, 2.0, -0.5, 0.01, 0.02, -0.03};
        const auto updated = model.withOptimizationUpdate(
            {CameraInstanceId("extended-updated"), CameraDefinitionId("extended-definition"), delta}, selection);
        PLACAMERA_ASSERT_OK(updated);
        const auto* frame = dynamic_cast<const FramePinholeModel*>(updated.value().get());
        PT_ASSERT_NE(frame, nullptr);
        const FrameCalibration calibration = frame->pinholeDefinition().calibration();
        PT_EXPECT_DOUBLE_EQ(calibration.f, 110.0);
        PT_EXPECT_DOUBLE_EQ(calibration.b1, 2.0);
        PT_EXPECT_DOUBLE_EQ(calibration.b2, -0.5);
        PT_EXPECT_DOUBLE_EQ(calibration.k4, 0.01);
        PT_EXPECT_DOUBLE_EQ(calibration.p3, 0.02);
        PT_EXPECT_DOUBLE_EQ(calibration.p4, -0.03);
        PT_EXPECT_FALSE(model.withOptimizationUpdate(
            {CameraInstanceId("wrong-size"), CameraDefinitionId("wrong-definition"), {0.0}}, selection));
    }

    PT_TEST(OptimizationContractTest, SelectsOnlyApplicableProjectionParametersAndValidatesUpdates)
    {
        using Model = FrameProjectionModel;
        using Parameter = FrameOptimizationParameter;
        auto selection = FrameOptimizationSelection::none();
        selection.set(Parameter::Xi)
            .set(Parameter::Alpha)
            .set(Parameter::Beta)
            .set(Parameter::Omega)
            .set(Parameter::Lambda);
        PT_EXPECT_EQ(makeFrameModel().optimizationLayout(selection).parameterCount(), 0U);
        PT_EXPECT_EQ(makeFrameModel(Model::Fisheye).optimizationLayout(selection).parameterCount(), 0U);
        PT_EXPECT_EQ(makeFrameModel(Model::Spherical).optimizationLayout().parameterCount(), 6U);

        struct Case
        {
            Model projection;
            FrameProjectionParameters initial;
            std::vector<const char*> names;
            std::vector<double> delta;
            FrameProjectionParameters expected;
            std::vector<double> invalid;
        };
        for (const auto& test : std::vector<Case>{
                 {Model::Unified, {.xi = 0.5}, {"projection.xi"}, {0.25}, {.xi = 0.75}, {-1.0}},
                 {Model::ExtendedUnified, {.alpha = 0.25, .frontHemisphereOnly = true},
                  {"projection.alpha", "projection.beta"}, {0.125, 0.5},
                  {.alpha = 0.375, .beta = 1.5, .frontHemisphereOnly = true}, {0.0, -1.0}},
                 {Model::DoubleSphere, {.xi = -0.25, .alpha = 0.5}, {"projection.xi", "projection.alpha"},
                  {0.5, -0.125}, {.xi = 0.25, .alpha = 0.375}, {0.0, 0.6}},
                 {Model::Fov, {.omega = 0.75}, {"projection.omega"}, {-0.5}, {.omega = 0.25}, {3.0}},
                 {Model::Division, {.lambda = 0.125}, {"projection.lambda"}, {-0.25}, {.lambda = -0.125},
                  {std::numeric_limits<double>::infinity()}}})
        {
            PT_SCOPED_TRACE(frameProjectionModelName(test.projection));
            const auto model = makeFrameModel(test.projection, test.initial);
            const auto layout = model.optimizationLayout(selection);
            PT_ASSERT_TRUE(layout.isValid());
            PT_ASSERT_EQ(layout.parameterCount(), test.names.size());
            PT_ASSERT_EQ(layout.blocks.size(), test.names.size());
            PT_EXPECT_EQ(model.optimizationLayout().parameterCount(), 19U + test.names.size());
            for (std::size_t i = 0; i < test.names.size(); ++i)
            {
                PT_EXPECT_EQ(layout.blocks[i].name, test.names[i]);
                PT_EXPECT_EQ(layout.blocks[i].offset, i);
                PT_EXPECT_TRUE(layout.blocks[i].affectsDefinition);
            }
            const CameraInstanceId instance("updated");
            const CameraDefinitionId definition("new-definition");
            PT_EXPECT_FALSE(model.withOptimizationUpdate({instance, std::nullopt, test.delta}, selection));
            PT_EXPECT_FALSE(model.withOptimizationUpdate({instance, definition, test.invalid}, selection));
            const auto result = model.withOptimizationUpdate({instance, definition, test.delta}, selection);
            PLACAMERA_ASSERT_OK(result);
            const auto* updated = dynamic_cast<const FramePinholeModel*>(result.value().get());
            PT_ASSERT_NE(updated, nullptr);
            PT_EXPECT_EQ(updated->pinholeDefinition().intrinsics().projection, test.expected);
            PT_EXPECT_EQ(model.pinholeDefinition().intrinsics().projection, test.initial);
        }
    }

    PT_TEST(OptimizationContractTest, RejectsOutOfRangeAndUnusedProjectionCoefficients)
    {
        using Model = FrameProjectionModel;
        for (const auto model : {Model::Perspective, Model::Unified, Model::ExtendedUnified, Model::DoubleSphere})
        {
            PT_EXPECT_THROW(makeFrameModel(model, {.omega = 0.25}), CameraValidationError);
            PT_EXPECT_THROW(makeFrameModel(model, {.lambda = 0.25}), CameraValidationError);
        }
        PT_EXPECT_THROW(makeFrameModel(Model::Fov, {.omega = std::numbers::pi}), CameraValidationError);
        PT_EXPECT_THROW(makeFrameModel(Model::Fov, {.omega = -std::numbers::pi}), CameraValidationError);
        PT_EXPECT_THROW(makeFrameModel(Model::Fov, {.lambda = 0.1}), CameraValidationError);
        PT_EXPECT_THROW(makeFrameModel(Model::Division, {.omega = 0.2}), CameraValidationError);
        PT_EXPECT_THROW(makeFrameModel(Model::Division, {.lambda = std::numeric_limits<double>::quiet_NaN()}),
                     CameraValidationError);
        for (const auto model : {Model::Fov, Model::Division})
        {
            PT_EXPECT_THROW(makeFrameModel(model, {.xi = 0.1}), CameraValidationError);
            PT_EXPECT_THROW(makeFrameModel(model, {.frontHemisphereOnly = true}), CameraValidationError);
        }
    }

    PT_TEST(OptimizationContractTest, PlacesSelectedShapeBetweenBrownAndRollingShutter)
    {
        CameraAcquisitionState acquisition;
        acquisition.rollingShutterMode = RollingShutterMode::Regularized;
        const auto model = makeFrameModel(FrameProjectionModel::DoubleSphere, {.xi = 0.5, .alpha = 0.25}, acquisition);
        auto selection = FrameOptimizationSelection::none();
        selection.set(FrameOptimizationParameter::RollingTranslation)
            .set(FrameOptimizationParameter::Alpha)
            .set(FrameOptimizationParameter::P4);
        const auto layout = model.optimizationLayout(selection);
        PT_ASSERT_EQ(layout.blocks.size(), 3U);
        PT_EXPECT_EQ(layout.blocks[0].name, "calibration.p4");
        PT_EXPECT_EQ(layout.blocks[1].name, "projection.alpha");
        PT_EXPECT_EQ(layout.blocks[2].name, "rolling_shutter.translation");
        PT_EXPECT_EQ(layout.parameterCount(), 4U);
        const auto result = model.withOptimizationUpdate(
            {CameraInstanceId("updated"), CameraDefinitionId("new-definition"), {0.01, 0.125, 0.1, -0.2}}, selection);
        PLACAMERA_ASSERT_OK(result);
        const auto* updated = dynamic_cast<const FramePinholeModel*>(result.value().get());
        PT_ASSERT_NE(updated, nullptr);
        PT_EXPECT_DOUBLE_EQ(updated->pinholeDefinition().calibration().p4, 0.01);
        PT_EXPECT_DOUBLE_EQ(updated->pinholeDefinition().intrinsics().projection.xi, 0.5);
        PT_EXPECT_DOUBLE_EQ(updated->pinholeDefinition().intrinsics().projection.alpha, 0.375);
        PT_EXPECT_DOUBLE_EQ(updated->acquisition().rollingShutter.translation[0], 0.1);
        PT_EXPECT_DOUBLE_EQ(updated->acquisition().rollingShutter.translation[1], -0.2);
    }

    PT_TEST(OptimizationContractTest, RejectsWrongSizedOrNonFiniteUpdates)
    {
        const FramePinholeModel model = makeFrameModel();
        PT_EXPECT_FALSE(model.withOptimizationUpdate({CameraInstanceId("short"), std::nullopt, {0.0}}));
        std::vector<double> invalid(15, 0.0);
        invalid[0] = std::numeric_limits<double>::quiet_NaN();
        PT_EXPECT_FALSE(model.withOptimizationUpdate({CameraInstanceId("nan"), std::nullopt, invalid}));
    }

    PT_TEST(OptimizationContractTest, SelectsRollingShutterParametersByModeAndInitialization)
    {
        const FramePinholeModel base = makeFrameModel();
        const auto definition = FramePinholeDefinition::create(CameraDefinitionId("rolling-definition"),
                                                               base.pinholeDefinition().intrinsics(),
                                                               base.pinholeDefinition().distortion(),
                                                               base.pinholeDefinition().pixelConvention(),
                                                               base.groundFrame());
        CameraAcquisitionState regularized;
        regularized.rollingShutterMode = RollingShutterMode::Regularized;
        const FramePinholeModel regularized_model = FramePinholeModel::create(CameraInstanceId("regularized"),
                                                                              base.imageId(),
                                                                              definition,
                                                                              base.imageSize(),
                                                                              base.pose(),
                                                                              base.captureTime(),
                                                                              regularized);
        const OptimizationLayout regularized_layout = regularized_model.optimizationLayout();
        PT_EXPECT_EQ(regularized_layout.parameterCount(), 21U);
        PT_EXPECT_EQ(regularized_layout.blocks.back().name, "rolling_shutter.translation");
        PT_EXPECT_EQ(regularized_layout.blocks.back().size, 2U);

        CameraAcquisitionState full;
        full.rollingShutterMode = RollingShutterMode::Full;
        const FramePinholeModel full_model = FramePinholeModel::create(CameraInstanceId("full"),
                                                                       base.imageId(),
                                                                       definition,
                                                                       base.imageSize(),
                                                                       base.pose(),
                                                                       base.captureTime(),
                                                                       full);
        PT_EXPECT_EQ(full_model.optimizationLayout().parameterCount(), 25U);

        full.rollingShutterInitialized = true;
        const FramePinholeModel initialized_model = FramePinholeModel::create(CameraInstanceId("initialized"),
                                                                              base.imageId(),
                                                                              definition,
                                                                              base.imageSize(),
                                                                              base.pose(),
                                                                              base.captureTime(),
                                                                              full);
        PT_EXPECT_EQ(initialized_model.optimizationLayout().parameterCount(), 25U);

        FrameCalibration spherical_calibration;
        spherical_calibration.f = 100.0;
        spherical_calibration.cx = 50.0;
        spherical_calibration.cy = 50.0;
        const auto spherical_definition = FramePinholeDefinition::create(CameraDefinitionId("spherical-definition"),
                                                                         spherical_calibration,
                                                                         PixelConvention::PixelCenter,
                                                                         base.groundFrame(),
                                                                         false,
                                                                         1.0,
                                                                         1,
                                                                         1,
                                                                         FrameProjectionModel::Spherical);
        const auto spherical_model = FramePinholeModel::create(
            CameraInstanceId("spherical"), base.imageId(), spherical_definition, base.imageSize(), base.pose());
        PT_EXPECT_EQ(spherical_model.optimizationLayout().parameterCount(), 6U);
    }

} // namespace
