#include <placamera/frame_camera.h>
#include <placamera/linescan_camera.h>
#include <placamera/rpc_camera.h>
#include <placamera/state_codec.h>

#include "result_assertions.h"

#include <memory>
#include <string>
#include <utility>

namespace
{

    using namespace placamera;

    FramePinholeModel makeFrameModel()
    {
        FrameCalibration calibration;
        calibration.f = 810.0;
        calibration.cx = 500.0;
        calibration.cy = 400.0;
        calibration.b1 = -10.0;
        calibration.b2 = 0.25;
        calibration.k1 = 0.01;
        calibration.k4 = -0.00003;
        calibration.p2 = -0.002;
        calibration.p3 = 0.00007;
        calibration.p4 = -0.000006;
        calibration.principalPointDecomposition = PrincipalPointDecomposition{400.0, 300.0, 100.0, 100.0};
        const auto definition = FramePinholeDefinition::create(CameraDefinitionId("frame-definition"),
                                                               calibration,
                                                               PixelConvention::PixelCenter,
                                                               FrameId("world"),
                                                               false,
                                                               0.01);
        return FramePinholeModel::create(
            CameraInstanceId("frame-instance"),
            ImageId("frame-image"),
            definition,
            ImageSize{1000, 800},
            Pose::create(FrameId("world"), {1.0, 2.0, 3.0}, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}),
            TimeReference::create(TimeScale::Utc, 42.0));
    }

    RpcModel makeRpcModel()
    {
        RpcParameters parameters;
        parameters.lineOffset = 500.0;
        parameters.sampleOffset = 500.0;
        parameters.latitudeOffset = 20.0;
        parameters.longitudeOffset = 110.0;
        parameters.heightOffset = 1000.0;
        parameters.lineScale = 1000.0;
        parameters.sampleScale = 1000.0;
        parameters.latitudeScale = 0.1;
        parameters.longitudeScale = 0.1;
        parameters.heightScale = 1000.0;
        parameters.lineNumerator[2] = 1.0;
        parameters.lineDenominator[0] = 1.0;
        parameters.sampleNumerator[1] = 1.0;
        parameters.sampleNumerator[3] = 0.25;
        parameters.sampleDenominator[0] = 1.0;
        parameters.errorBiasMeters = 3.0;
        const auto definition =
            RpcDefinition::create(CameraDefinitionId("rpc-definition"), FrameId("wgs84-ecef"), parameters);
        RpcImageCorrection correction;
        correction.sampleOffsetPixels = 2.0;
        correction.lineOffsetPixels = -1.0;
        return RpcModel::create(
            CameraInstanceId("rpc-instance"), ImageId("rpc-image"), definition, ImageSize{1000, 1000}, correction);
    }

    LineScanModel makeLineScanModel()
    {
        LineScanOptics optics;
        optics.focalLengthMillimeters = 10.0;
        optics.samplePitchMillimeters = 0.01;
        optics.principalSample = 5.0;
        optics.distortionK1 = 0.001;
        MetashapeCalibration calibration;
        calibration.f = 980.0;
        calibration.cx = 512.25;
        calibration.cy = 384.75;
        calibration.b1 = 3.0;
        calibration.b2 = -0.4;
        calibration.k1 = 0.01;
        calibration.k2 = -0.001;
        calibration.k3 = 0.0002;
        calibration.k4 = -0.00003;
        calibration.p1 = 0.0005;
        calibration.p2 = -0.0004;
        calibration.p3 = 0.00007;
        calibration.p4 = -0.000005;
        calibration.principalPointDecomposition = PrincipalPointDecomposition{400.0, 300.0, 112.25, 84.75};
        optics.completeCalibration = calibration;
        const auto definition =
            LineScanDefinition::create(CameraDefinitionId("line-definition"), FrameId("moon-fixed"), optics);
        const RotationMatrix identity{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
        TrajectoryKnotConstraints first_constraints;
        first_constraints.positionFixed = false;
        first_constraints.positionSigmaMeters = Vector3{{1.0, 2.0, 3.0}};
        auto trajectory = LineScanTrajectory::create(
            {TrajectorySample{
                 TimeReference::create(TimeScale::Tdb, 0.0), {0.0, -1.0, 0.0}, identity, first_constraints},
             TrajectorySample{TimeReference::create(TimeScale::Tdb, 1.0), {0.0, 1.0, 0.0}, identity}});
        LineTiming timing;
        timing.timeScale = TimeScale::Tdb;
        timing.segments = {{0.5, 0.0, 0.1}, {5.5, 0.5, 0.2}};
        LineScanTrajectoryBias bias;
        bias.translationMeters = {1.0, 2.0, 3.0};
        bias.timeOffsetSeconds = 0.25;
        return LineScanModel::create(CameraInstanceId("line-instance"),
                                     ImageId("line-image"),
                                     definition,
                                     ImageSize{1000, 11},
                                     std::move(trajectory),
                                     std::move(timing),
                                     bias,
                                     std::nullopt,
                                     LineScanTimeOffsetPrior{0.2, 0.05});
    }

    RasterModelPtr roundTrip(const RasterModel& source)
    {
        const auto encoded_definition = encodeCameraDefinitionJson(source.definition());
        const auto encoded_instance = encodeCameraInstanceJson(source);
        PLACAMERA_EXPECT_OK(encoded_definition);
        PLACAMERA_EXPECT_OK(encoded_instance);
        if (!encoded_definition || !encoded_instance)
        {
            return nullptr;
        }

        const auto definition_state = decodeCameraDefinitionJson(encoded_definition.value());
        const auto instance_state = decodeCameraInstanceJson(encoded_instance.value());
        PLACAMERA_EXPECT_OK(definition_state);
        PLACAMERA_EXPECT_OK(instance_state);
        if (!definition_state || !instance_state)
        {
            return nullptr;
        }

        ModelRegistry registry;
        PT_EXPECT_TRUE(registerBuiltinJsonModelFactories(registry));
        const auto definition = registry.createDefinition(definition_state.value());
        PLACAMERA_EXPECT_OK(definition);
        if (!definition)
        {
            return nullptr;
        }
        auto instance = registry.createInstance(instance_state.value(), definition.value());
        PLACAMERA_EXPECT_OK(instance);
        if (!instance)
        {
            return nullptr;
        }
        return instance.value();
    }

    PT_TEST(CameraStateCodecTest, RetainsFixedDirectionPinholeCalibration)
    {
        const auto base = makeFrameModel();
        FrameCalibration c;
        c.f = 1000;
        c.b1 = 200;
        c.cx = 503;
        c.cy = 398;
        c.principalPointDecomposition = PrincipalPointDecomposition{500, 400, 3, -2};
        c.direction = DistortionDirection::ObservedToIdeal;
        c.fixedDirection = FixedDirectionDecentering{0.7, 1.2};
        c.k1 = -0.02;
        c.p1 = 0.001;
        c.p2 = -0.002;
        const auto definition = FramePinholeDefinition::create(CameraDefinitionId("fixed"), c,
            PixelConvention::PixelCenter, base.groundFrame(), false, 0.01);
        const auto source = FramePinholeModel::create(base.instanceId(), base.imageId(), definition,
                                                      base.imageSize(), base.pose());
        const auto restored = roundTrip(source);
        const auto* frame = dynamic_cast<const FramePinholeModel*>(restored.get());
        PT_ASSERT_NE(frame, nullptr);
        PT_EXPECT_EQ(frame->pinholeDefinition().calibration(), c);
        PT_EXPECT_EQ(frame->parameterSchemaVersion(), 7);
    }

    PT_TEST(CameraStateCodecTest, RetainsObservedToIdealAndInputAffineCalibration)
    {
        const auto base = makeFrameModel();
        auto c = base.pinholeDefinition().calibration();
        c.direction = DistortionDirection::ObservedToIdeal;
        c.affineX = 0.002;
        c.affineY = -0.003;
        c.axes.lower[3] = 0.00004;
        const auto definition = FramePinholeDefinition::create(CameraDefinitionId("directed"), c,
            PixelConvention::PixelCorner, base.groundFrame(), false, 0.0055, 1, 1,
            FrameProjectionModel::EquidistantFisheye);
        const auto source = FramePinholeModel::create(base.instanceId(), base.imageId(), definition,
                                                      base.imageSize(), base.pose());
        const auto restored = roundTrip(source);
        const auto* frame = dynamic_cast<const FramePinholeModel*>(restored.get());
        PT_ASSERT_NE(frame, nullptr);
        PT_EXPECT_EQ(frame->pinholeDefinition().calibration(), c);
        PT_EXPECT_EQ(frame->parameterSchemaVersion(), 6);
    }

    PT_TEST(CameraStateCodecTest, RoundTripsFrameDefinitionAndInstanceDeterministically)
    {
        const FramePinholeModel source = makeFrameModel();
        const auto first = encodeCameraDefinitionJson(source.definition());
        const auto second = encodeCameraDefinitionJson(source.definition());
        PT_ASSERT_TRUE(first);
        PT_ASSERT_TRUE(second);
        PT_EXPECT_EQ(first.value(), second.value());

        const auto restored_base = roundTrip(source);
        PT_ASSERT_NE(restored_base, nullptr);
        const auto* restored = dynamic_cast<const FramePinholeModel*>(restored_base.get());
        PT_ASSERT_NE(restored, nullptr);
        PT_EXPECT_EQ(restored->instanceId(), source.instanceId());
        PT_EXPECT_EQ(restored->pose().center, source.pose().center);
        PT_EXPECT_EQ(restored->pinholeDefinition().intrinsics().focalX, source.pinholeDefinition().intrinsics().focalX);
        PT_EXPECT_EQ(restored->pinholeDefinition().intrinsics().skew, source.pinholeDefinition().intrinsics().skew);
        PT_EXPECT_EQ(restored->pinholeDefinition().distortion().radialK4,
                  source.pinholeDefinition().distortion().radialK4);
        PT_EXPECT_EQ(restored->pinholeDefinition().distortion().tangentialP4,
                  source.pinholeDefinition().distortion().tangentialP4);
        PT_EXPECT_EQ(restored->pinholeDefinition().distortion().tangentialConvention,
                  BrownTangentialConvention::Metashape);
        PT_EXPECT_EQ(restored->pinholeDefinition().principalPointDecomposition(),
                  source.pinholeDefinition().principalPointDecomposition());
        PT_EXPECT_EQ(restored->captureTime(), source.captureTime());
    }

    PT_TEST(CameraStateCodecTest, MigratesLegacyFiveCoefficientFrameDefinition)
    {
        const std::string schema_one =
            R"json({"kind":"placamera.definition","envelope_schema":1,"model_type":"frame_pinhole","definition_id":"legacy-frame","ground_frame":"world","parameter_schema":1,"parameters":{"intrinsics":{"focal_x":800.0,"focal_y":810.0,"principal_x":500.0,"principal_y":400.0,"pixel_pitch":0.01,"u_axis_sign":1,"v_axis_sign":1},"distortion":{"radial_k1":0.01,"radial_k2":-0.002,"radial_k3":0.0001,"tangential_p1":0.003,"tangential_p2":-0.004},"pixel_convention":"pixel_center","depth_axis_flipped":false}})json";
        const auto state = decodeCameraDefinitionJson(schema_one);
        PLACAMERA_ASSERT_OK(state);
        ModelRegistry registry;
        PT_ASSERT_TRUE(registerBuiltinJsonModelFactories(registry));
        const auto definition = registry.createDefinition(state.value());
        PLACAMERA_ASSERT_OK(definition);
        const auto* frame = dynamic_cast<const FramePinholeDefinition*>(definition.value().get());
        PT_ASSERT_NE(frame, nullptr);
        PT_EXPECT_EQ(frame->parameterSchemaVersion(), FramePinholeDefinition::ParameterSchemaVersion);
        PT_EXPECT_EQ(frame->distortion().tangentialConvention, BrownTangentialConvention::OpenCv);
        PT_EXPECT_DOUBLE_EQ(frame->distortion().radialK4, 0.0);
        PT_EXPECT_DOUBLE_EQ(frame->intrinsics().skew, 0.0);

        const auto migrated = encodeCameraDefinitionJson(*definition.value());
        PLACAMERA_ASSERT_OK(migrated);
        PT_EXPECT_NE(migrated.value().find("\"parameter_schema\":4"), std::string::npos);
        PT_EXPECT_NE(migrated.value().find("\"tangential_convention\":\"opencv\""), std::string::npos);
        PT_EXPECT_NE(migrated.value().find("\"projection_model\":\"frame_pinhole\""), std::string::npos);
    }

    PT_TEST(CameraStateCodecTest, MigratesSchemaTwoFrameDefinitionWithExplicitDefaults)
    {
        const std::string schema_two =
            R"json({"kind":"placamera.definition","envelope_schema":1,"model_type":"frame_pinhole","definition_id":"schema-two-frame","ground_frame":"world","parameter_schema":2,"parameters":{"intrinsics":{"focal_x":802.0,"focal_y":800.0,"principal_x":500.0,"principal_y":400.0,"pixel_pitch":0.01,"u_axis_sign":1,"v_axis_sign":1,"skew":0.25},"distortion":{"radial_k1":0.01,"radial_k2":-0.002,"radial_k3":0.0001,"radial_k4":-0.00001,"tangential_p1":0.003,"tangential_p2":-0.004,"tangential_p3":0.0002,"tangential_p4":-0.00003,"tangential_convention":"metashape"},"pixel_convention":"pixel_center","depth_axis_flipped":false}})json";
        const auto state = decodeCameraDefinitionJson(schema_two);
        PLACAMERA_ASSERT_OK(state);
        ModelRegistry registry;
        PT_ASSERT_TRUE(registerBuiltinJsonModelFactories(registry));
        const auto definition = registry.createDefinition(state.value());
        PLACAMERA_ASSERT_OK(definition);
        const auto* frame = dynamic_cast<const FramePinholeDefinition*>(definition.value().get());
        PT_ASSERT_NE(frame, nullptr);
        PT_EXPECT_EQ(frame->projectionModel(), FrameProjectionModel::Perspective);
        PT_EXPECT_FALSE(frame->sensorMount().masterSensorId);
        PT_EXPECT_DOUBLE_EQ(frame->intrinsics().skew, 0.25);
        PT_EXPECT_DOUBLE_EQ(frame->distortion().tangentialP4, -0.00003);
    }

    PT_TEST(CameraStateCodecTest, RoundTripsProjectionTopologyAndRollingShutter)
    {
        FrameCalibration calibration;
        calibration.f = 500.0;
        calibration.cx = 320.0;
        calibration.cy = 240.0;
        SensorMountState mount;
        mount.masterSensorId = CameraDefinitionId("master-sensor");
        mount.translation = {0.1, -0.2, 0.3};
        mount.fixedTranslation = false;
        mount.fixedRotation = true;
        const auto definition = FramePinholeDefinition::create(CameraDefinitionId("equisolid-definition"),
                                                               calibration,
                                                               PixelConvention::PixelCenter,
                                                               FrameId("world"),
                                                               false,
                                                               1.0,
                                                               1,
                                                               1,
                                                               FrameProjectionModel::EquisolidFisheye,
                                                               mount);
        CameraAcquisitionState acquisition;
        acquisition.role = CameraRole::Keyframe;
        acquisition.captureGroupId = CaptureGroupId("capture-group");
        acquisition.masterCameraId = CameraInstanceId("master-camera");
        acquisition.layerIndex = 3;
        acquisition.rollingShutterMode = RollingShutterMode::Full;
        acquisition.rollingShutter.translation = {0.04, -0.02, 0.01};
        acquisition.rollingShutter.rotationVector = {0.001, -0.002, 0.003};
        acquisition.rollingShutterInitialized = true;
        const auto source = FramePinholeModel::create(
            CameraInstanceId("equisolid-instance"),
            ImageId("equisolid-image"),
            definition,
            {640, 480},
            Pose::create(FrameId("world"), {1.0, 2.0, 3.0}, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}),
            TimeReference::create(TimeScale::Utc, 12.0),
            acquisition);

        const auto restored_base = roundTrip(source);
        PT_ASSERT_NE(restored_base, nullptr);
        const auto* restored = dynamic_cast<const FramePinholeModel*>(restored_base.get());
        PT_ASSERT_NE(restored, nullptr);
        PT_EXPECT_EQ(restored->modelType(), "frame_equisolid_fisheye");
        PT_EXPECT_EQ(restored->pinholeDefinition().projectionModel(), FrameProjectionModel::EquisolidFisheye);
        PT_ASSERT_TRUE(restored->pinholeDefinition().sensorMount().masterSensorId);
        PT_EXPECT_EQ(*restored->pinholeDefinition().sensorMount().masterSensorId, CameraDefinitionId("master-sensor"));
        PT_EXPECT_EQ(restored->pinholeDefinition().sensorMount().translation, mount.translation);
        PT_EXPECT_EQ(restored->acquisition().role, CameraRole::Keyframe);
        PT_ASSERT_TRUE(restored->acquisition().captureGroupId);
        PT_EXPECT_EQ(*restored->acquisition().captureGroupId, CaptureGroupId("capture-group"));
        PT_ASSERT_TRUE(restored->acquisition().masterCameraId);
        PT_EXPECT_EQ(*restored->acquisition().masterCameraId, CameraInstanceId("master-camera"));
        PT_EXPECT_EQ(restored->acquisition().layerIndex, 3U);
        PT_EXPECT_EQ(restored->acquisition().rollingShutterMode, RollingShutterMode::Full);
        PT_EXPECT_EQ(restored->acquisition().rollingShutter.translation, acquisition.rollingShutter.translation);
        PT_EXPECT_EQ(restored->acquisition().rollingShutter.rotationVector, acquisition.rollingShutter.rotationVector);
        PT_EXPECT_TRUE(restored->acquisition().rollingShutterInitialized);
    }

    PT_TEST(CameraStateCodecTest, RoundTripsDoubleSphereParametersAndGeometry)
    {
        FrameCalibration calibration;
        calibration.f = 220.0;
        calibration.cx = 400.0;
        calibration.cy = 300.0;
        calibration.principalPointDecomposition = PrincipalPointDecomposition{390.0, 295.0, 10.0, 5.0};
        const FrameProjectionParameters parameters{.xi = -0.2, .alpha = 0.65};
        const auto definition = FramePinholeDefinition::create(CameraDefinitionId("double-sphere-definition"),
                                                               calibration,
                                                               PixelConvention::PixelCenter,
                                                               FrameId("world"),
                                                               false,
                                                               1.0,
                                                               1,
                                                               1,
                                                               FrameProjectionModel::DoubleSphere,
                                                               {},
                                                               parameters);
        const auto encoded = encodeCameraDefinitionJson(*definition);
        PT_ASSERT_TRUE(encoded);
        PT_EXPECT_NE(encoded.value().find("\"parameter_schema\":5"), std::string::npos);
        PT_EXPECT_EQ(encoded.value().find("\"omega\""), std::string::npos);
        PT_EXPECT_EQ(encoded.value().find("\"lambda\""), std::string::npos);
        const auto source = FramePinholeModel::create(
            CameraInstanceId("double-sphere-instance"),
            ImageId("double-sphere-image"),
            definition,
            {800, 600},
            Pose::create(FrameId("world"), {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}));
        const auto restored_base = roundTrip(source);
        const auto* restored = dynamic_cast<const FramePinholeModel*>(restored_base.get());
        PT_ASSERT_NE(restored, nullptr);
        PT_EXPECT_EQ(restored->pinholeDefinition().intrinsics().projection, parameters);
        PT_EXPECT_EQ(restored->pinholeDefinition().calibration().principalPointDecomposition,
                  calibration.principalPointDecomposition);
        const auto projected = restored->groundToImage({FrameId("world"), {0.3, -0.4, 1.0}});
        PLACAMERA_ASSERT_OK(projected);
        PT_EXPECT_NEAR(projected.value().image.sample, 475.6889893130453, 1.0e-11);
    }

    PT_TEST(CameraStateCodecTest, RoundTripsFovAndDivisionWithBrownAndRejectsMismatchedShape)
    {
        const auto base = makeFrameModel();
        for (const auto model : {FrameProjectionModel::Fov, FrameProjectionModel::Division})
        {
            const bool fov = model == FrameProjectionModel::Fov;
            const auto shape = fov ? FrameProjectionParameters{.omega = -0.75}
                                   : FrameProjectionParameters{.lambda = 0.125};
            auto intrinsics = base.pinholeDefinition().intrinsics();
            intrinsics.projection = shape;
            const auto definition = FramePinholeDefinition::create(
                CameraDefinitionId("radial-definition"), intrinsics, base.pinholeDefinition().distortion(),
                PixelConvention::PixelCenter, base.groundFrame(), false, model);
            PT_EXPECT_EQ(definition->modelType(), fov ? "frame_fov" : "frame_division");
            const auto source = FramePinholeModel::create(
                base.instanceId(), base.imageId(), definition, base.imageSize(), base.pose());
            const auto restored_base = roundTrip(source);
            const auto* restored = dynamic_cast<const FramePinholeModel*>(restored_base.get());
            PT_ASSERT_NE(restored, nullptr);
            PT_EXPECT_EQ(restored->pinholeDefinition().projectionModel(), model);
            PT_EXPECT_EQ(restored->pinholeDefinition().intrinsics().projection, shape);
            PT_EXPECT_EQ(restored->pinholeDefinition().distortion().radialK4,
                      base.pinholeDefinition().distortion().radialK4);

            auto encoded = encodeCameraDefinitionJson(*definition);
            PT_ASSERT_TRUE(encoded);
            const std::string key = fov ? "\"omega\"" : "\"lambda\"";
            const auto pos = encoded.value().find(key);
            PT_ASSERT_NE(pos, std::string::npos);
            auto malformed = encoded.value();
            malformed.replace(pos, key.size(), fov ? "\"lambda\"" : "\"omega\"");
            const auto state = decodeCameraDefinitionJson(malformed);
            PT_ASSERT_TRUE(state);
            ModelRegistry registry;
            PT_ASSERT_TRUE(registerBuiltinJsonModelFactories(registry));
            PT_EXPECT_FALSE(registry.createDefinition(state.value()));
        }
    }

    PT_TEST(CameraStateCodecTest, MigratesPoseOnlyFrameInstanceToDefaultAcquisition)
    {
        const FramePinholeModel source = makeFrameModel();
        const auto encoded_definition = encodeCameraDefinitionJson(source.definition());
        PT_ASSERT_TRUE(encoded_definition);
        const auto definition_state = decodeCameraDefinitionJson(encoded_definition.value());
        PT_ASSERT_TRUE(definition_state);
        const std::string legacy_instance =
            R"json({"kind":"placamera.instance","envelope_schema":1,"model_type":"frame_pinhole","instance_id":"legacy-instance","image_id":"legacy-image","definition_id":"frame-definition","instance_schema":1,"image_size":{"samples":1000,"lines":800},"capture_time":null,"state":{"pose":{"center":[1.0,2.0,3.0],"camera_to_world_rotation":[1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0]}}})json";
        const auto instance_state = decodeCameraInstanceJson(legacy_instance);
        PLACAMERA_ASSERT_OK(instance_state);

        ModelRegistry registry;
        PT_ASSERT_TRUE(registerBuiltinJsonModelFactories(registry));
        const auto definition = registry.createDefinition(definition_state.value());
        PLACAMERA_ASSERT_OK(definition);
        const auto restored_base = registry.createInstance(instance_state.value(), definition.value());
        PLACAMERA_ASSERT_OK(restored_base);
        const auto* restored = dynamic_cast<const FramePinholeModel*>(restored_base.value().get());
        PT_ASSERT_NE(restored, nullptr);
        PT_EXPECT_EQ(restored->acquisition().role, CameraRole::Regular);
        PT_EXPECT_EQ(restored->acquisition().rollingShutterMode, RollingShutterMode::Disabled);
        PT_EXPECT_FALSE(restored->acquisition().captureGroupId);
        PT_EXPECT_FALSE(restored->acquisition().masterCameraId);
    }

    PT_TEST(CameraStateCodecTest, RoundTripsRpcAndLineScanModels)
    {
        const RpcModel rpc = makeRpcModel();
        const auto restored_rpc_base = roundTrip(rpc);
        PT_ASSERT_NE(restored_rpc_base, nullptr);
        const auto* restored_rpc = dynamic_cast<const RpcModel*>(restored_rpc_base.get());
        PT_ASSERT_NE(restored_rpc, nullptr);
        PT_EXPECT_DOUBLE_EQ(restored_rpc->imageCorrection().sampleOffsetPixels, 2.0);
        PT_EXPECT_EQ(restored_rpc->rpcDefinition().parameters().lineNumerator,
                  rpc.rpcDefinition().parameters().lineNumerator);

        const LineScanModel line_scan = makeLineScanModel();
        const auto restored_line_base = roundTrip(line_scan);
        PT_ASSERT_NE(restored_line_base, nullptr);
        const auto* restored_line = dynamic_cast<const LineScanModel*>(restored_line_base.get());
        PT_ASSERT_NE(restored_line, nullptr);
        PT_EXPECT_EQ(restored_line->trajectory().samples().size(), 2U);
        PT_EXPECT_EQ(restored_line->lineTiming().segments.size(), 2U);
        PT_EXPECT_DOUBLE_EQ(restored_line->trajectoryBias().timeOffsetSeconds, 0.25);
        PT_EXPECT_FALSE(restored_line->trajectory().samples()[0].constraints.positionFixed);
        PT_ASSERT_TRUE(restored_line->trajectory().samples()[0].constraints.positionSigmaMeters.has_value());
        PT_EXPECT_EQ(*restored_line->trajectory().samples()[0].constraints.positionSigmaMeters, (Vector3{1.0, 2.0, 3.0}));
        PT_ASSERT_TRUE(restored_line->timeOffsetPrior().has_value());
        PT_EXPECT_DOUBLE_EQ(restored_line->timeOffsetPrior()->meanSeconds, 0.2);
        PT_ASSERT_TRUE(restored_line->lineScanDefinition().optics().completeCalibration);
        PT_EXPECT_EQ(restored_line->lineScanDefinition().optics().completeCalibration,
                  line_scan.lineScanDefinition().optics().completeCalibration);
    }

    PT_TEST(CameraStateCodecTest, RoundTripsGroundRpcCorrectionWithoutChangingDomains)
    {
        const RpcModel base = makeRpcModel();
        RpcGroundCorrection correction;
        correction.sampleOffsetPixels = 1.0;
        correction.lineOffsetPixels = -2.0;
        correction.sampleLongitudePixelsPerDegree = 3.0;
        correction.sampleLatitudePixelsPerDegree = 4.0;
        correction.sampleHeightPixelsPerMeter = 5.0;
        correction.lineLongitudePixelsPerDegree = 6.0;
        correction.lineLatitudePixelsPerDegree = 7.0;
        correction.lineHeightPixelsPerMeter = 8.0;
        const RpcModel model =
            RpcModel::createWithCorrection(CameraInstanceId("ground-rpc"),
                                           base.imageId(),
                                           std::make_shared<const RpcDefinition>(base.rpcDefinition()),
                                           base.imageSize(),
                                           RpcCorrection::groundCoordinates(correction));
        const auto encoded = encodeCameraInstanceJson(model);
        PLACAMERA_ASSERT_OK(encoded);
        PT_EXPECT_NE(encoded.value().find("\"instance_schema\":2"), std::string::npos);
        PT_EXPECT_NE(encoded.value().find("\"correction_domain\":\"ground_coordinates\""), std::string::npos);

        const auto restored_base = roundTrip(model);
        const auto* restored = dynamic_cast<const RpcModel*>(restored_base.get());
        PT_ASSERT_NE(restored, nullptr);
        PT_EXPECT_EQ(restored->correctionDomain(), RpcCorrectionDomain::GroundCoordinates);
        PT_ASSERT_NE(restored->groundCorrection(), nullptr);
        PT_EXPECT_DOUBLE_EQ(restored->groundCorrection()->lineHeightPixelsPerMeter, 8.0);
    }

    PT_TEST(CameraStateCodecTest, MigratesRpcSchemaOneAndRejectsDomainPayloadMismatch)
    {
        const RpcModel model = makeRpcModel();
        const auto definition_json = encodeCameraDefinitionJson(model.definition());
        PT_ASSERT_TRUE(definition_json);
        ModelRegistry registry;
        PT_ASSERT_TRUE(registerBuiltinJsonModelFactories(registry));
        const auto definition_state = decodeCameraDefinitionJson(definition_json.value());
        PT_ASSERT_TRUE(definition_state);
        const auto definition = registry.createDefinition(definition_state.value());
        PT_ASSERT_TRUE(definition);

        const std::string schema_one =
            R"json({"kind":"placamera.instance","envelope_schema":1,"model_type":"rpc00b","instance_id":"legacy-rpc","image_id":"rpc-image","definition_id":"rpc-definition","instance_schema":1,"image_size":{"samples":1000,"lines":1000},"capture_time":null,"state":{"image_correction":{"sample_offset":1.0,"sample_sample":2.0,"sample_line":3.0,"line_offset":4.0,"line_sample":5.0,"line_line":6.0}}})json";
        const auto legacy_state = decodeCameraInstanceJson(schema_one);
        PLACAMERA_ASSERT_OK(legacy_state);
        const auto legacy = registry.createInstance(legacy_state.value(), definition.value());
        PLACAMERA_ASSERT_OK(legacy);
        const auto* rpc = dynamic_cast<const RpcModel*>(legacy.value().get());
        PT_ASSERT_NE(rpc, nullptr);
        PT_EXPECT_EQ(rpc->correctionDomain(), RpcCorrectionDomain::NormalizedImage);
        const auto migrated = encodeCameraInstanceJson(*rpc);
        PT_ASSERT_TRUE(migrated);
        PT_EXPECT_NE(migrated.value().find("\"instance_schema\":2"), std::string::npos);

        const std::string mismatched =
            R"json({"kind":"placamera.instance","envelope_schema":1,"model_type":"rpc00b","instance_id":"bad-rpc","image_id":"rpc-image","definition_id":"rpc-definition","instance_schema":2,"image_size":{"samples":1000,"lines":1000},"capture_time":null,"state":{"correction_domain":"ground_coordinates","normalized_image_correction":{"sample_offset":0.0,"sample_sample":0.0,"sample_line":0.0,"line_offset":0.0,"line_sample":0.0,"line_line":0.0}}})json";
        const auto mismatched_state = decodeCameraInstanceJson(mismatched);
        PT_ASSERT_TRUE(mismatched_state);
        PT_EXPECT_FALSE(registry.createInstance(mismatched_state.value(), definition.value()));
    }

    PT_TEST(CameraStateCodecTest, MigratesLineScanSchemaOneToCurrentDefinition)
    {
        const std::string schema_one =
            R"json({"kind":"placamera.definition","envelope_schema":1,"model_type":"planetary_linescan","definition_id":"legacy-line","ground_frame":"moon-fixed","parameter_schema":1,"parameters":{"optics":{"focal_length_mm":10.0,"sample_pitch_mm":0.01,"principal_sample":5.0,"distortion_k1":0.0},"pixel_convention":"pixel_center"}})json";
        const auto state = decodeCameraDefinitionJson(schema_one);
        PLACAMERA_ASSERT_OK(state);
        ModelRegistry registry;
        PT_ASSERT_TRUE(registerBuiltinJsonModelFactories(registry));
        const auto definition = registry.createDefinition(state.value());
        PLACAMERA_ASSERT_OK(definition);
        PT_EXPECT_EQ(definition.value()->parameterSchemaVersion(), LineScanDefinition::ParameterSchemaVersion);

        const auto migrated = encodeCameraDefinitionJson(*definition.value());
        PLACAMERA_ASSERT_OK(migrated);
        PT_EXPECT_NE(migrated.value().find("\"parameter_schema\":3"), std::string::npos);
        PT_EXPECT_NE(migrated.value().find("\"distortion_model\":\"radial_normalized\""), std::string::npos);
        const auto* line = dynamic_cast<const LineScanDefinition*>(definition.value().get());
        PT_ASSERT_NE(line, nullptr);
        PT_EXPECT_FALSE(line->optics().completeCalibration);
    }

    PT_TEST(CameraStateCodecTest, MigratesLineScanInstanceSchemaOneWithFixedKnots)
    {
        const LineScanModel current = makeLineScanModel();
        const auto definition_json = encodeCameraDefinitionJson(current.definition());
        PT_ASSERT_TRUE(definition_json);
        ModelRegistry registry;
        PT_ASSERT_TRUE(registerBuiltinJsonModelFactories(registry));
        const auto definition_state = decodeCameraDefinitionJson(definition_json.value());
        PT_ASSERT_TRUE(definition_state);
        const auto definition = registry.createDefinition(definition_state.value());
        PT_ASSERT_TRUE(definition);

        const std::string schema_one =
            R"json({"kind":"placamera.instance","envelope_schema":1,"model_type":"planetary_linescan","instance_id":"legacy-line","image_id":"line-image","definition_id":"line-definition","instance_schema":1,"image_size":{"samples":1000,"lines":11},"capture_time":null,"state":{"trajectory":{"kind":"samples","samples":[{"time":{"scale":"tdb","seconds":0.0},"center":[0.0,-1.0,0.0],"camera_to_world_rotation":[1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0]},{"time":{"scale":"tdb","seconds":1.0},"center":[0.0,1.0,0.0],"camera_to_world_rotation":[1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0]}]},"timing":{"line_zero":0.5,"start_time_seconds":0.0,"seconds_per_line":0.1,"time_scale":"tdb","segments":[]},"bias":{"translation_m":[0.0,0.0,0.0],"rotation_rad":[0.0,0.0,0.0],"time_offset_seconds":0.0}}})json";
        const auto state = decodeCameraInstanceJson(schema_one);
        PLACAMERA_ASSERT_OK(state);
        const auto restored = registry.createInstance(state.value(), definition.value());
        PLACAMERA_ASSERT_OK(restored);
        const auto* line = dynamic_cast<const LineScanModel*>(restored.value().get());
        PT_ASSERT_NE(line, nullptr);
        PT_EXPECT_TRUE(line->trajectory().samples()[0].constraints.positionFixed);
        PT_EXPECT_TRUE(line->trajectory().samples()[0].constraints.rotationFixed);
        PT_EXPECT_FALSE(line->timeOffsetPrior());

        const auto migrated = encodeCameraInstanceJson(*line);
        PT_ASSERT_TRUE(migrated);
        PT_EXPECT_NE(migrated.value().find("\"instance_schema\":2"), std::string::npos);
        PT_EXPECT_NE(migrated.value().find("\"position_fixed\":true"), std::string::npos);
        PT_EXPECT_NE(migrated.value().find("\"time_offset_prior\":null"), std::string::npos);
    }

    PT_TEST(CameraStateCodecTest, RejectsUnknownEnvelopeFieldsAndDefinitionMismatch)
    {
        const std::string unknown =
            R"json({"kind":"placamera.definition","envelope_schema":1,"model_type":"frame_pinhole","definition_id":"d","ground_frame":"world","parameter_schema":1,"parameters":{},"unknown":true})json";
        PT_EXPECT_FALSE(decodeCameraDefinitionJson(unknown));

        const FramePinholeModel frame = makeFrameModel();
        const RpcModel rpc = makeRpcModel();
        const auto frame_instance_json = encodeCameraInstanceJson(frame);
        const auto rpc_definition_json = encodeCameraDefinitionJson(rpc.definition());
        PT_ASSERT_TRUE(frame_instance_json);
        PT_ASSERT_TRUE(rpc_definition_json);
        const auto frame_state = decodeCameraInstanceJson(frame_instance_json.value());
        const auto rpc_state = decodeCameraDefinitionJson(rpc_definition_json.value());
        PT_ASSERT_TRUE(frame_state);
        PT_ASSERT_TRUE(rpc_state);

        ModelRegistry registry;
        PT_ASSERT_TRUE(registerBuiltinJsonModelFactories(registry));
        const auto rpc_definition = registry.createDefinition(rpc_state.value());
        PT_ASSERT_TRUE(rpc_definition);
        PT_EXPECT_FALSE(registry.createInstance(frame_state.value(), rpc_definition.value()));
    }

} // namespace
