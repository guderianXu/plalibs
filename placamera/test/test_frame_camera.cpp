#include <placamera/frame_camera.h>
#include <placamera/frame_kernel_adapter.h>
#include <placamera/frame_numeric_state.h>

#include "result_assertions.h"

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>

namespace
{

    using namespace placamera;

    std::shared_ptr<const FramePinholeDefinition>
    makeDefinition(bool depthAxisFlipped = false,
                   int uAxisSign = 1,
                   int vAxisSign = 1,
                   BrownConradyDistortion distortion = {},
                   PixelConvention convention = PixelConvention::PixelCenter)
    {
        FrameIntrinsics intrinsics;
        intrinsics.focalX = 100.0;
        intrinsics.focalY = 110.0;
        intrinsics.principalX = 50.0;
        intrinsics.principalY = 60.0;
        intrinsics.pixelPitch = 0.01;
        intrinsics.uAxisSign = uAxisSign;
        intrinsics.vAxisSign = vAxisSign;
        return FramePinholeDefinition::create(
            CameraDefinitionId("definition-1"), intrinsics, distortion, convention, FrameId("world"), depthAxisFlipped);
    }

    FramePinholeModel makeModel(std::shared_ptr<const FramePinholeDefinition> definition,
                                std::optional<TimeReference> captureTime = std::nullopt)
    {
        return FramePinholeModel::create(CameraInstanceId("instance-1"),
                                         ImageId("image-1"),
                                         std::move(definition),
                                         ImageSize{1000, 800},
                                         Pose::create(FrameId("world"),
                                                      {0.0, 0.0, 0.0},
                                                      RotationMatrix{{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}}),
                                         captureTime);
    }

    PT_TEST(FramePinholeModelTest, ProjectsAndUnprojectsWithExplicitFrames)
    {
        const FramePinholeModel model = makeModel(makeDefinition());
        const auto projected = model.groundToImage(GroundCoordinate{FrameId("world"), {1.0, 2.0, 10.0}});
        PLACAMERA_ASSERT_OK(projected);
        PT_EXPECT_NEAR(projected.value().image.sample, 60.0, 1.0e-12);
        PT_EXPECT_NEAR(projected.value().image.line, 82.0, 1.0e-12);
        PT_ASSERT_TRUE(projected.value().positiveDepth.has_value());
        PT_EXPECT_DOUBLE_EQ(*projected.value().positiveDepth, 10.0);

        const auto ground = model.imageToGroundAtDepth(projected.value().image, *projected.value().positiveDepth);
        PLACAMERA_ASSERT_OK(ground);
        PT_EXPECT_NEAR(ground.value().position[0], 1.0, 1.0e-9);
        PT_EXPECT_NEAR(ground.value().position[1], 2.0, 1.0e-9);
        PT_EXPECT_NEAR(ground.value().position[2], 10.0, 1.0e-9);
        PT_EXPECT_EQ(ground.value().frame, FrameId("world"));
    }

    PT_TEST(FramePinholeModelTest, RebindsImageGridWithoutLosingCameraIdentityOrCaptureTime)
    {
        const FramePinholeModel model = makeModel(makeDefinition(), TimeReference::create(TimeScale::Tdb, 42.0));
        const FramePinholeModel resized = model.withImageSize(ImageSize{1200, 900});

        PT_EXPECT_EQ(resized.imageSize().samples, 1200);
        PT_EXPECT_EQ(resized.imageSize().lines, 900);
        PT_EXPECT_EQ(resized.instanceId(), model.instanceId());
        PT_EXPECT_EQ(resized.definitionId(), model.definitionId());
        PT_EXPECT_EQ(resized.imageId(), model.imageId());
        PT_EXPECT_EQ(resized.groundFrame(), model.groundFrame());
        PT_EXPECT_EQ(resized.captureTime(), model.captureTime());
        PT_EXPECT_DOUBLE_EQ(resized.pinholeDefinition().intrinsics().focalX,
                         model.pinholeDefinition().intrinsics().focalX);
        PT_EXPECT_THROW(model.withImageSize(ImageSize{0, 900}), CameraValidationError);
    }

    PT_TEST(FramePinholeModelTest, BindsCentralGeometryWithCanonicalImmutableOwnership)
    {
        static_assert(std::is_same_v<CentralCameraGeometry, FramePinholeGeometry>);
        static_assert(std::is_same_v<CameraModelPtr<CentralCameraModel>, std::shared_ptr<const FramePinholeModel>>);

        CentralCameraGeometry geometry{makeDefinition(),
                                       Pose::create(FrameId("world"),
                                                    {0.0, 0.0, 0.0},
                                                    RotationMatrix{{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}})};
        CameraAcquisitionState acquisition;
        acquisition.role = CameraRole::Keyframe;
        const auto model = bindCentralCamera(std::move(geometry),
                                             {CameraInstanceId("bound-instance"),
                                              ImageId("bound-image"),
                                              ImageSize{1000, 800},
                                              std::nullopt,
                                              acquisition});

        PLACAMERA_ASSERT_OK(model);
        PT_EXPECT_EQ(model.value()->instanceId(), CameraInstanceId("bound-instance"));
        PT_EXPECT_EQ(model.value()->acquisition().role, CameraRole::Keyframe);
    }

    PT_TEST(FramePinholeModelTest, SignedDepthSupportsNearPlaneClipping)
    {
        const FramePinholeModel model = makeModel(makeDefinition());
        const auto front = model.signedDepth(GroundCoordinate{FrameId("world"), {0.0, 0.0, 2.0}});
        const auto behind = model.signedDepth(GroundCoordinate{FrameId("world"), {0.0, 0.0, -3.0}});
        const auto plane = model.signedDepth(GroundCoordinate{FrameId("world"), {0.0, 0.0, 0.0}});
        PLACAMERA_ASSERT_OK(front);
        PLACAMERA_ASSERT_OK(behind);
        PLACAMERA_ASSERT_OK(plane);
        PT_EXPECT_DOUBLE_EQ(front.value(), 2.0);
        PT_EXPECT_DOUBLE_EQ(behind.value(), -3.0);
        PT_EXPECT_DOUBLE_EQ(plane.value(), 0.0);
        const auto projected = model.groundToImage(GroundCoordinate{FrameId("world"), {0.0, 0.0, 2.0}});
        PLACAMERA_ASSERT_OK(projected);
        PT_ASSERT_TRUE(projected.value().positiveDepth.has_value());
        PT_EXPECT_DOUBLE_EQ(front.value(), *projected.value().positiveDepth);

        const FramePinholeModel flipped = makeModel(makeDefinition(true));
        const auto flipped_front = flipped.signedDepth(GroundCoordinate{FrameId("world"), {0.0, 0.0, -3.0}});
        PLACAMERA_ASSERT_OK(flipped_front);
        PT_EXPECT_DOUBLE_EQ(flipped_front.value(), 3.0);

        const auto wrong_frame = model.signedDepth(GroundCoordinate{FrameId("other"), {0.0, 0.0, 2.0}});
        PT_EXPECT_FALSE(wrong_frame);
        PT_EXPECT_EQ(wrong_frame.errorCode(), CameraErrorCode::FrameMismatch);
        const auto non_finite =
            model.signedDepth(GroundCoordinate{FrameId("world"), {0.0, 0.0, std::numeric_limits<double>::infinity()}});
        PT_EXPECT_FALSE(non_finite);
        PT_EXPECT_EQ(non_finite.errorCode(), CameraErrorCode::InvalidArgument);
    }

    PT_TEST(FramePinholeModelTest, SignedProjectionKeepsBehindCameraDiagnosticsSeparateFromPositiveDepth)
    {
        const FramePinholeModel model = makeModel(makeDefinition());
        const FramePinholeNumericState state = FramePinholeNumericState::fromModel(model);
        const GroundCoordinate behind{FrameId("world"), {1.0, 2.0, -10.0}};

        PT_EXPECT_FALSE(model.groundToImage(behind));
        const auto model_projection = model.groundToImageSigned(behind);
        const auto state_projection = state.groundToImageSigned(behind);
        PLACAMERA_ASSERT_OK(model_projection);
        PLACAMERA_ASSERT_OK(state_projection);
        PT_EXPECT_FALSE(model_projection.value().positiveDepth);
        PT_EXPECT_FALSE(state_projection.value().positiveDepth);
        PT_EXPECT_DOUBLE_EQ(model_projection.value().image.sample, 40.0);
        PT_EXPECT_DOUBLE_EQ(model_projection.value().image.line, 38.0);
        PT_EXPECT_DOUBLE_EQ(state_projection.value().image.sample, model_projection.value().image.sample);
        PT_EXPECT_DOUBLE_EQ(state_projection.value().image.line, model_projection.value().image.line);
        const auto signed_depth = state.signedDepth(behind);
        PT_ASSERT_TRUE(signed_depth);
        PT_EXPECT_DOUBLE_EQ(signed_depth.value(), -10.0);

        const GroundCoordinate focal_plane{FrameId("world"), {1.0, 2.0, 0.0}};
        PT_EXPECT_FALSE(model.groundToImageSigned(focal_plane));
        PT_EXPECT_EQ(model.groundToImageSigned(GroundCoordinate{FrameId("other"), behind.position}).errorCode(),
                  CameraErrorCode::FrameMismatch);
    }

    PT_TEST(FramePinholeModelTest, ImplementsUniformRasterModelContract)
    {
        const FramePinholeModel frame_model = makeModel(makeDefinition(), TimeReference::create(TimeScale::Tdb, 42.0));
        const RasterModel& model = frame_model;

        PT_EXPECT_EQ(model.modelType(), "frame_pinhole");
        PT_EXPECT_EQ(model.parameterSchemaVersion(), FramePinholeDefinition::ParameterSchemaVersion);
        PT_EXPECT_TRUE(model.capabilities().contains(CapabilityKind::Projection));
        PT_EXPECT_TRUE(model.capabilities().contains(CapabilityKind::ImagingLocus));

        const auto locus = model.imageToImagingLocus(ImageCoordinate{50.0, 60.0});
        PLACAMERA_ASSERT_OK(locus);
        PT_EXPECT_EQ(locus.value().origin.frame, FrameId("world"));
        PT_EXPECT_EQ(locus.value().origin.position, (Vector3{0.0, 0.0, 0.0}));
        PT_EXPECT_NEAR(locus.value().direction[0], 0.0, 1.0e-12);
        PT_EXPECT_NEAR(locus.value().direction[1], 0.0, 1.0e-12);
        PT_EXPECT_NEAR(locus.value().direction[2], 1.0, 1.0e-12);
        PT_ASSERT_TRUE(locus.value().acquisitionTime.has_value());
        PT_EXPECT_DOUBLE_EQ(locus.value().acquisitionTime->seconds, 42.0);
    }

    PT_TEST(FramePinholeModelTest, InvertsBrownConradyDistortion)
    {
        BrownConradyDistortion distortion;
        distortion.radialK1 = 0.03;
        distortion.radialK2 = -0.002;
        distortion.tangentialP1 = 0.0015;
        distortion.tangentialP2 = -0.0007;
        const FramePinholeModel model = makeModel(makeDefinition(false, 1, 1, distortion));

        const GroundCoordinate expected{FrameId("world"), {0.4, -0.3, 5.0}};
        const auto projected = model.groundToImage(expected);
        PLACAMERA_ASSERT_OK(projected);
        const auto normalized = model.pinholeDefinition().undistortPixel(projected.value().image);
        PLACAMERA_ASSERT_OK(normalized);
        PT_EXPECT_NEAR(normalized.value()[0], expected.position[0] / expected.position[2], 1.0e-8);
        PT_EXPECT_NEAR(normalized.value()[1], expected.position[1] / expected.position[2], 1.0e-8);
        EvaluationOptions bounded_options;
        bounded_options.requireInsideImage = true;
        const auto bounded = model.pinholeDefinition().undistortPixel(projected.value().image, bounded_options);
        PT_EXPECT_FALSE(bounded);
        PT_EXPECT_EQ(bounded.errorCode(), CameraErrorCode::InvalidArgument);
        const auto restored = model.imageToGroundAtDepth(projected.value().image, 5.0);
        PLACAMERA_ASSERT_OK(restored);
        PT_EXPECT_LT(restored.achievedPrecisionPixels(), 1.0e-7);
        PT_EXPECT_NEAR(restored.value().position[0], expected.position[0], 1.0e-8);
        PT_EXPECT_NEAR(restored.value().position[1], expected.position[1], 1.0e-8);
        PT_EXPECT_NEAR(restored.value().position[2], expected.position[2], 1.0e-8);
    }

    PT_TEST(FramePinholeModelTest, MatchesExtendedMetashapeFrameCalibration)
    {
        const FrameCalibration calibration{
            615.0, 512.25, 383.75, 2.0, -0.7, 0.012, -0.0015, 0.0002, -0.00003, 0.0004, -0.0003, 0.00007, -0.000006};
        const auto definition = FramePinholeDefinition::create(
            CameraDefinitionId("metashape-definition"), calibration, PixelConvention::PixelCenter, FrameId("world"));
        const FramePinholeModel model = makeModel(definition);
        const GroundCoordinate ground{FrameId("world"), {0.31, -0.19, 0.93}};
        const auto projected = model.groundToImage(ground);
        PLACAMERA_ASSERT_OK(projected);
        PT_EXPECT_NEAR(projected.value().image.sample, 718.547972308942, 1.0e-12);
        PT_EXPECT_NEAR(projected.value().image.line, 257.8015871234144, 1.0e-12);

        const auto restored = model.imageToGroundAtDepth(projected.value().image, 0.93);
        PLACAMERA_ASSERT_OK(restored);
        PT_EXPECT_NEAR(restored.value().position[0], ground.position[0], 1.0e-10);
        PT_EXPECT_NEAR(restored.value().position[1], ground.position[1], 1.0e-10);
        PT_EXPECT_NEAR(restored.value().position[2], ground.position[2], 1.0e-12);
        PT_EXPECT_EQ(definition->distortion().tangentialConvention, BrownTangentialConvention::Metashape);
        PT_EXPECT_DOUBLE_EQ(definition->intrinsics().focalX, calibration.f + calibration.b1);
        PT_EXPECT_DOUBLE_EQ(definition->intrinsics().skew, calibration.b2);
        PT_EXPECT_DOUBLE_EQ(definition->calibration().p4, calibration.p4);
    }

    PT_TEST(FramePinholeDefinitionTest, PreservesExactImageCenterAndPrincipalOffsets)
    {
        FrameCalibration calibration;
        calibration.f = 1345.2434677738593;
        calibration.principalPointDecomposition =
            PrincipalPointDecomposition{400.0, 300.0, 287.1311760596414, -84.61526522602229};
        calibration.cx =
            calibration.principalPointDecomposition->imageCenterX + calibration.principalPointDecomposition->cxOffset;
        calibration.cy =
            calibration.principalPointDecomposition->imageCenterY + calibration.principalPointDecomposition->cyOffset;
        const auto definition = FramePinholeDefinition::create(
            CameraDefinitionId("exact-principal"), calibration, PixelConvention::PixelCenter, FrameId("world"));
        const ImageCoordinate pixel{595.1800537109375, 498.72274780273438};
        const auto normalized = definition->undistortPixel(pixel);
        PLACAMERA_ASSERT_OK(normalized);
        const double expected_x =
            ((pixel.sample - 400.0) - calibration.principalPointDecomposition->cxOffset) / calibration.f;
        const double expected_y =
            ((pixel.line - 300.0) - calibration.principalPointDecomposition->cyOffset) / calibration.f;
        PT_EXPECT_DOUBLE_EQ(normalized.value()[0], expected_x);
        PT_EXPECT_DOUBLE_EQ(normalized.value()[1], expected_y);
        PT_EXPECT_NE(normalized.value()[0], (pixel.sample - calibration.cx) / calibration.f);

        FrameCalibration stale = calibration;
        stale.cx = std::nextafter(stale.cx, std::numeric_limits<double>::infinity());
        stale.cy = std::nextafter(stale.cy, std::numeric_limits<double>::infinity());
        const auto stale_definition = FramePinholeDefinition::create(
            CameraDefinitionId("stale-principal"), stale, PixelConvention::PixelCenter, FrameId("world"));
        const auto stale_normalized = stale_definition->undistortPixel(pixel);
        PLACAMERA_ASSERT_OK(stale_normalized);
        PT_EXPECT_DOUBLE_EQ(stale_normalized.value()[0], (pixel.sample - stale.cx) / stale.f);
        PT_EXPECT_DOUBLE_EQ(stale_normalized.value()[1], (pixel.line - stale.cy) / stale.f);
    }

    PT_TEST(FramePinholeDefinitionTest, ScalesAndOptimizesPrincipalOffsetsWithoutLosingImageCenter)
    {
        FrameCalibration calibration;
        calibration.f = 800.0;
        calibration.principalPointDecomposition = PrincipalPointDecomposition{400.0, 300.0, 12.25, -7.75};
        calibration.cx = 412.25;
        calibration.cy = 292.25;
        const auto definition = FramePinholeDefinition::create(
            CameraDefinitionId("principal-source"), calibration, PixelConvention::PixelCenter, FrameId("world"));

        const auto scaled = definition->scaledIntrinsics(CameraDefinitionId("principal-scaled"), 0.5, 2.0);
        PT_ASSERT_TRUE(scaled->principalPointDecomposition());
        const PrincipalPointDecomposition& scaled_principal = *scaled->principalPointDecomposition();
        PT_EXPECT_DOUBLE_EQ(scaled_principal.imageCenterX, (400.0 + 0.5) * 0.5 - 0.5);
        PT_EXPECT_DOUBLE_EQ(scaled_principal.imageCenterY, (300.0 + 0.5) * 2.0 - 0.5);
        PT_EXPECT_DOUBLE_EQ(scaled_principal.cxOffset, 12.25 * 0.5);
        PT_EXPECT_DOUBLE_EQ(scaled_principal.cyOffset, -7.75 * 2.0);
        PT_EXPECT_DOUBLE_EQ(scaled->intrinsics().principalX, scaled_principal.imageCenterX + scaled_principal.cxOffset);
        PT_EXPECT_DOUBLE_EQ(scaled->intrinsics().principalY, scaled_principal.imageCenterY + scaled_principal.cyOffset);

        FrameOptimizationSelection selection = FrameOptimizationSelection::none();
        selection.set(FrameOptimizationParameter::Cx).set(FrameOptimizationParameter::Cy);
        const OptimizationUpdate update{
            CameraInstanceId("principal-updated"), CameraDefinitionId("principal-updated-definition"), {0.25, -0.5}};
        const auto updated = makeModel(definition).withOptimizationUpdate(update, selection);
        PLACAMERA_ASSERT_OK(updated);
        const auto* frame = dynamic_cast<const FramePinholeModel*>(updated.value().get());
        PT_ASSERT_NE(frame, nullptr);
        const FrameCalibration updated_calibration = frame->pinholeDefinition().calibration();
        PT_ASSERT_TRUE(updated_calibration.principalPointDecomposition);
        PT_EXPECT_DOUBLE_EQ(updated_calibration.principalPointDecomposition->imageCenterX, 400.0);
        PT_EXPECT_DOUBLE_EQ(updated_calibration.principalPointDecomposition->imageCenterY, 300.0);
        PT_EXPECT_DOUBLE_EQ(updated_calibration.principalPointDecomposition->cxOffset, 12.5);
        PT_EXPECT_DOUBLE_EQ(updated_calibration.principalPointDecomposition->cyOffset, -8.25);
        PT_EXPECT_DOUBLE_EQ(updated_calibration.cx, 412.5);
        PT_EXPECT_DOUBLE_EQ(updated_calibration.cy, 291.75);
    }

    PT_TEST(FramePinholeModelTest, KeepsLegacyOpenCvTangentialConventionStable)
    {
        BrownConradyDistortion legacy;
        legacy.tangentialP1 = 0.0015;
        legacy.tangentialP2 = -0.0007;
        const auto legacy_definition = makeDefinition(false, 1, 1, legacy);
        FrameCalibration equivalent = legacy_definition->calibration();
        const auto extended_definition = FramePinholeDefinition::create(CameraDefinitionId("extended-equivalent"),
                                                                        equivalent,
                                                                        PixelConvention::PixelCenter,
                                                                        FrameId("world"),
                                                                        false,
                                                                        0.01);
        const GroundCoordinate ground{FrameId("world"), {0.4, -0.3, 5.0}};
        const auto legacy_projection = makeModel(legacy_definition).groundToImage(ground);
        const auto extended_projection = makeModel(extended_definition).groundToImage(ground);
        PT_ASSERT_TRUE(legacy_projection);
        PT_ASSERT_TRUE(extended_projection);
        PT_EXPECT_DOUBLE_EQ(legacy_projection.value().image.sample, extended_projection.value().image.sample);
        PT_EXPECT_DOUBLE_EQ(legacy_projection.value().image.line, extended_projection.value().image.line);

        legacy.tangentialP3 = 0.1;
        PT_EXPECT_THROW(makeDefinition(false, 1, 1, legacy), CameraValidationError);
    }

    PT_TEST(FramePinholeModelTest, MatchesMetashapeProjectionFamiliesAndInverseRays)
    {
        FrameCalibration calibration;
        calibration.f = 400.0;
        calibration.cx = 407.5;
        calibration.cy = 295.75;
        struct Expectation
        {
            FrameProjectionModel model;
            double sample;
            double line;
        };
        const std::array<Expectation, 6> expectations{{
            {FrameProjectionModel::Perspective, 507.5, 255.75},
            {FrameProjectionModel::Fisheye, 505.1833041813559, 256.67667832745764},
            {FrameProjectionModel::EquidistantFisheye, 505.1833041813559, 256.67667832745764},
            {FrameProjectionModel::EquisolidFisheye, 504.9019766555284, 256.78920933778863},
            {FrameProjectionModel::Spherical, 505.49146525074565, 257.06536046298834},
            {FrameProjectionModel::Cylindrical, 505.49146525074565, 256.94429999418674},
        }};
        const Vector3 camera_point{0.25, -0.1, 1.0};
        const double norm = std::sqrt(camera_point[0] * camera_point[0] + camera_point[1] * camera_point[1] +
                                      camera_point[2] * camera_point[2]);

        for (const Expectation& expectation : expectations)
        {
            const auto definition = FramePinholeDefinition::create(CameraDefinitionId("projection-definition"),
                                                                   calibration,
                                                                   PixelConvention::PixelCenter,
                                                                   FrameId("world"),
                                                                   false,
                                                                   1.0,
                                                                   1,
                                                                   1,
                                                                   expectation.model);
            const FramePinholeModel model = makeModel(definition);
            const auto projected = model.groundToImage(GroundCoordinate{FrameId("world"), camera_point});
            PLACAMERA_ASSERT_OK(projected);
            PT_EXPECT_NEAR(projected.value().image.sample, expectation.sample, 1.0e-12);
            PT_EXPECT_NEAR(projected.value().image.line, expectation.line, 1.0e-12);
            PT_EXPECT_EQ(model.modelType(), frameProjectionModelName(expectation.model));

            const auto locus = model.imageToImagingLocus(projected.value().image);
            PLACAMERA_ASSERT_OK(locus);
            PT_EXPECT_NEAR(locus.value().direction[0], camera_point[0] / norm, 1.0e-10);
            PT_EXPECT_NEAR(locus.value().direction[1], camera_point[1] / norm, 1.0e-10);
            PT_EXPECT_NEAR(locus.value().direction[2], camera_point[2] / norm, 1.0e-10);
        }
    }

    PT_TEST(FramePinholeModelTest, ProjectsAdditionalWideAngleFamiliesWithBrownDistortion)
    {
        struct Sample
        {
            FrameProjectionModel model;
            FrameProjectionParameters parameters;
            double sample;
            double line;
        };
        const std::array<Sample, 7> samples{{
            {FrameProjectionModel::Fov, {.omega = 0.8}, 466.4125, 215.475},
            {FrameProjectionModel::Division, {.lambda = 0.2}, 470.16343204768737, 210.7010864847615},
            {FrameProjectionModel::Unified, {.xi = 0.35}, 447.5904044374942, 239.4303943522801},
            {FrameProjectionModel::ExtendedUnified, {.alpha = 0.7, .beta = 1.2}, 460.41407734932994, 223.10935610085278},
            {FrameProjectionModel::DoubleSphere, {.xi = -0.2, .alpha = 0.65}, 476.3111323781232, 202.87674060966134},
            {FrameProjectionModel::StereographicFisheye, {}, 462.6692543618501, 220.23913081219078},
            {FrameProjectionModel::OrthographicFisheye, {}, 459.3273555790244, 224.49245653578708},
        }};
        const GroundCoordinate point{FrameId("world"), {0.3, -0.4, 1.0}};
        for (const auto& sample : samples)
        {
            FrameIntrinsics intrinsics{220.0, 210.0, 400.0, 300.0};
            intrinsics.projection = sample.parameters;
            const auto model = makeModel(FramePinholeDefinition::create(CameraDefinitionId("wide-angle"),
                                                                        intrinsics,
                                                                        BrownConradyDistortion{0.025},
                                                                        PixelConvention::PixelCenter,
                                                                        point.frame,
                                                                        false,
                                                                        sample.model));
            const auto projected = model.groundToImage(point);
            PLACAMERA_ASSERT_OK(projected);
            PT_EXPECT_NEAR(projected.value().image.sample, sample.sample, 1.0e-11);
            PT_EXPECT_NEAR(projected.value().image.line, sample.line, 1.0e-11);
            const auto locus = model.imageToImagingLocus({sample.sample, sample.line});
            PLACAMERA_ASSERT_OK(locus);
            PT_EXPECT_NEAR(locus.value().direction[0], 0.2683281572999747, 1.0e-9);
            PT_EXPECT_NEAR(locus.value().direction[1], -0.3577708763999664, 1.0e-9);
            PT_EXPECT_NEAR(locus.value().direction[2], 0.8944271909999159, 1.0e-9);
        }
    }

    PT_TEST(FramePinholeModelTest, RejectsAmbiguousWideAngleRaysAndInvalidShapeParameters)
    {
        FrameIntrinsics intrinsics{100.0, 100.0, 200.0, 200.0};
        const auto define = [&](FrameProjectionModel model)
        {
            return FramePinholeDefinition::create(CameraDefinitionId("wide-angle-domain"),
                                                   intrinsics,
                                                   {},
                                                   PixelConvention::PixelCenter,
                                                   FrameId("world"),
                                                   false,
                                                   model);
        };
        const GroundCoordinate rear{FrameId("world"), {1.0, 0.0, -0.25}};
        const auto orthographic = makeModel(define(FrameProjectionModel::OrthographicFisheye));
        PT_EXPECT_FALSE(orthographic.groundToImage(rear));
        PT_EXPECT_EQ(orthographic.imageToImagingLocus({301.0, 200.0}).errorCode(), CameraErrorCode::OutsideModelDomain);
        const auto stereographic = makeModel(define(FrameProjectionModel::StereographicFisheye));
        const auto rear_pixel = stereographic.groundToImage(rear);
        PLACAMERA_ASSERT_OK(rear_pixel);
        const auto rear_ray = stereographic.imageToImagingLocus(rear_pixel.value().image);
        PLACAMERA_ASSERT_OK(rear_ray);
        PT_EXPECT_NEAR(rear_ray.value().direction[2], -0.242535625036333, 1.0e-12);
        PT_EXPECT_FALSE(stereographic.groundToImage({rear.frame, {0.0, 0.0, -1.0}}));

        intrinsics.projection = {.alpha = 0.8, .beta = 2.0};
        const auto extended = makeModel(define(FrameProjectionModel::ExtendedUnified));
        PT_EXPECT_EQ(extended.imageToImagingLocus({300.0, 200.0}).errorCode(), CameraErrorCode::OutsideModelDomain);
        intrinsics.projection.beta = 0.0;
        PT_EXPECT_THROW(define(FrameProjectionModel::ExtendedUnified), CameraValidationError);
        intrinsics.projection = {.xi = -1.0, .alpha = 0.6};
        PT_EXPECT_THROW(define(FrameProjectionModel::DoubleSphere), CameraValidationError);
    }

    PT_TEST(FramePinholeModelTest, OrthographicHorizonSurvivesRasterRounding)
    {
        const FrameIntrinsics intrinsics{100.0, 100.0, 200.0, 200.0};
        const auto model = makeModel(FramePinholeDefinition::create(CameraDefinitionId("orthographic"),
                                                                    intrinsics,
                                                                    {},
                                                                    PixelConvention::PixelCenter,
                                                                    FrameId("world"),
                                                                    false,
                                                                    FrameProjectionModel::OrthographicFisheye));
        const auto projected = model.groundToImage({FrameId("world"), {1.0, 4.0, 0.0}});
        PLACAMERA_ASSERT_OK(projected);
        const auto ray = model.imageToImagingLocus(projected.value().image);
        PLACAMERA_ASSERT_OK(ray);
        PT_EXPECT_NEAR(ray.value().direction[0], 0.242535625036333, 1.0e-12);
        PT_EXPECT_NEAR(ray.value().direction[1], 0.970142500145332, 1.0e-12);
        PT_EXPECT_NEAR(ray.value().direction[2], 0.0, 1.0e-12);
    }

    PT_TEST(FramePinholeModelTest, WideAngleShapeSurvivesNumericCalibrationWriteback)
    {
        FrameCalibration calibration;
        calibration.f = 220.0;
        calibration.cx = 400.0;
        calibration.cy = 300.0;
        calibration.principalPointDecomposition = PrincipalPointDecomposition{390.0, 295.0, 10.0, 5.0};
        const auto definition = FramePinholeDefinition::create(CameraDefinitionId("wide-angle"),
                                                               calibration,
                                                               PixelConvention::PixelCenter,
                                                               FrameId("world"),
                                                               false,
                                                               1.0,
                                                               1,
                                                               1,
                                                               FrameProjectionModel::DoubleSphere,
                                                               {},
                                                               {.xi = -0.2, .alpha = 0.65});
        auto state = FramePinholeNumericState::fromModel(makeModel(definition));
        calibration.k1 = 0.025;
        state.setCalibration(calibration);
        const auto resized = state.scaledIntrinsics(2.0, 0.5);
        const auto rebound =
            resized.toModel(CameraInstanceId("resized-camera"), CameraDefinitionId("resized-wide-angle"));
        PLACAMERA_ASSERT_OK(rebound);
        const auto projected = rebound.value()->groundToImage({FrameId("world"), {0.3, -0.4, 1.0}});
        PLACAMERA_ASSERT_OK(projected);
        PT_EXPECT_NEAR(projected.value().image.sample, 953.1222647562464, 1.0e-10);
        PT_EXPECT_NEAR(projected.value().image.line, 98.87591174791785, 1.0e-10);
    }

    PT_TEST(FramePinholeModelTest, DistinguishesFrontOnlyAndFullSphereFisheyeDomains)
    {
        FrameCalibration calibration;
        calibration.f = 400.0;
        calibration.cx = 407.5;
        calibration.cy = 295.75;
        const auto make_projection = [&](FrameProjectionModel projection)
        {
            return makeModel(FramePinholeDefinition::create(CameraDefinitionId("fisheye-domain"),
                                                            calibration,
                                                            PixelConvention::PixelCenter,
                                                            FrameId("world"),
                                                            false,
                                                            1.0,
                                                            1,
                                                            1,
                                                            projection));
        };
        const GroundCoordinate rear{FrameId("world"), {-1.0, 0.0, -0.5}};
        PT_EXPECT_FALSE(make_projection(FrameProjectionModel::Fisheye).groundToImage(rear));

        const auto equidistant = make_projection(FrameProjectionModel::EquidistantFisheye).groundToImage(rear);
        PLACAMERA_ASSERT_OK(equidistant);
        PT_EXPECT_NEAR(equidistant.value().image.sample, -406.27757431828104, 1.0e-12);
        PT_EXPECT_NEAR(equidistant.value().image.line, 295.75, 1.0e-12);
    }

    PT_TEST(FramePinholeModelTest, RejectsPixelsOutsideEachInverseProjectionDomain)
    {
        FrameCalibration calibration;
        calibration.f = 100.0;
        const auto model_for = [&](FrameProjectionModel projection)
        {
            return makeModel(FramePinholeDefinition::create(CameraDefinitionId("inverse-domain"),
                                                            calibration,
                                                            PixelConvention::PixelCenter,
                                                            FrameId("world"),
                                                            false,
                                                            1.0,
                                                            1,
                                                            1,
                                                            projection));
        };

        PT_EXPECT_EQ(model_for(FrameProjectionModel::Fisheye).imageToImagingLocus(ImageCoordinate{160.0, 0.0}).errorCode(),
                  CameraErrorCode::OutsideModelDomain);
        PT_EXPECT_EQ(model_for(FrameProjectionModel::EquidistantFisheye)
                      .imageToImagingLocus(ImageCoordinate{315.0, 0.0})
                      .errorCode(),
                  CameraErrorCode::OutsideModelDomain);
        PT_EXPECT_EQ(model_for(FrameProjectionModel::EquisolidFisheye)
                      .imageToImagingLocus(ImageCoordinate{200.0, 0.0})
                      .errorCode(),
                  CameraErrorCode::OutsideModelDomain);
        PT_EXPECT_EQ(
            model_for(FrameProjectionModel::Spherical).imageToImagingLocus(ImageCoordinate{0.0, 158.0}).errorCode(),
            CameraErrorCode::OutsideModelDomain);
        PT_EXPECT_EQ(
            model_for(FrameProjectionModel::Cylindrical).imageToImagingLocus(ImageCoordinate{315.0, 0.0}).errorCode(),
            CameraErrorCode::OutsideModelDomain);
    }

    FramePinholeModel motionCamera(CameraAcquisitionState acquisition, bool flipped = false)
    {
        const auto definition = FramePinholeDefinition::create(CameraDefinitionId("motion"),
                                                               FrameIntrinsics{1000, 1000, 500, 300, 1, -1, -1}, {},
                                                               PixelConvention::PixelCenter, FrameId("world"), flipped);
        return FramePinholeModel::create(CameraInstanceId("motion"), ImageId("image"), definition, {1000, 600},
                                         makeModel(definition).pose(), std::nullopt, acquisition);
    }

    PT_TEST(FrameKernelAdapter, ChecksUnsupportedModelsAndSignedAxes)
    {
        CameraAcquisitionState acquisition;
        acquisition.rollingShutterMode = RollingShutterMode::Full;
        acquisition.rollingShutter.translation = {0, 0.06, 0};
        PT_EXPECT_EQ(makeFrameKernel(motionCamera(acquisition)).errorCode(), CameraErrorCode::UnsupportedModel);
        const auto camera = motionCamera({}, true);
        const auto packed = makeFrameKernel(camera);
        PLACAMERA_ASSERT_OK(packed);
        const auto ref = camera.imageToImagingLocus({410, 208});
        PLACAMERA_ASSERT_OK(ref);
        kernel::Vec3 ray{};
        PT_ASSERT_EQ(kernel::unproject(*packed, {410, 208}, ray), kernel::Status::Ok);
        PT_EXPECT_NEAR(ray.x, ref.value().direction[0], 1e-14);
        PT_EXPECT_NEAR(ray.y, ref.value().direction[1], 1e-14);
        PT_EXPECT_NEAR(ray.z, ref.value().direction[2], 1e-14);
        const auto other = FramePinholeDefinition::create(CameraDefinitionId("sphere"),
            FrameIntrinsics{100, 100}, {}, PixelConvention::PixelCenter, FrameId("world"),
            false, FrameProjectionModel::Spherical);
        PT_EXPECT_EQ(makeFrameKernel(FramePinholeGeometry{other, camera.pose()}).errorCode(),
                     CameraErrorCode::UnsupportedModel);
    }

    PT_TEST(FrameInverse, InvertsBrownWhenFiniteDifferencesAreBelowPixelResolution)
    {
        // With this principal point, a 1e-7 step in normalized coordinates rounds to zero in pixels.
        const auto definition =
            FramePinholeDefinition::create(CameraDefinitionId("offset"), FrameIntrinsics{1, 1, 1e11, 1e11},
                                           BrownConradyDistortion{0.5}, PixelConvention::PixelCenter, FrameId("world"));
        const auto result = definition->undistortPixel({1e11 + 0.5625, 1e11});
        PLACAMERA_ASSERT_OK(result);
        PT_EXPECT_NEAR(result.value()[0], 0.5, 1e-5);
        PT_EXPECT_DOUBLE_EQ(result.value()[1], 0);
    }

    PT_TEST(FrameDerivatives, AxisLimitsAndErrors)
    {
        for (auto kind :
             {FrameProjectionModel::Fisheye, FrameProjectionModel::EquidistantFisheye,
              FrameProjectionModel::EquisolidFisheye, FrameProjectionModel::StereographicFisheye,
              FrameProjectionModel::OrthographicFisheye, FrameProjectionModel::Fov, FrameProjectionModel::Division})
        {
            const auto model = makeModel(
                FramePinholeDefinition::create(CameraDefinitionId("lens"), FrameIntrinsics{200, 250, 0, 0}, {},
                                               PixelConvention::PixelCenter, FrameId("world"), false, kind));
            const GroundCoordinate point{FrameId("world"), {0, 0, 2}};
            auto jac = model.groundToImageJacobian(point);
            PT_ASSERT_TRUE(jac);
            PT_EXPECT_DOUBLE_EQ(jac.value().ground[0][0], 100);
            PT_EXPECT_DOUBLE_EQ(jac.value().ground[1][1], 125);
            PT_EXPECT_EQ(model.poseJacobian(point).value(), jac.value().pose);
            PT_EXPECT_EQ(model.distortionJacobian(point).value(), jac.value().distortion);
            PT_EXPECT_EQ(model.intrinsicsJacobian(point).value(), jac.value().intrinsics);
            const auto inverse = model.imageToBearingJacobian({0, 0});
            PT_ASSERT_TRUE(inverse);
            PT_EXPECT_NEAR(inverse.value()[0][0], 0.005, 1e-15);
            PT_EXPECT_NEAR(inverse.value()[1][1], 0.004, 1e-15);
            PT_EXPECT_EQ(model.poseJacobian({FrameId("wrong"), {0, 0, 2}}).errorCode(), CameraErrorCode::FrameMismatch);
            if (kind == FrameProjectionModel::OrthographicFisheye)
            {
                PT_EXPECT_FALSE(model.imageToBearingJacobian({200, 0}));
            }
        }
    }

    PT_TEST(FrameInverse, RecomputesBranchWhenCalibrationChanges)
    {
        const auto def = FramePinholeDefinition::create(CameraDefinitionId("lens"), FrameIntrinsics{100, 100, 0, 0},
                                                        BrownConradyDistortion{-1.0}, PixelConvention::PixelCenter,
                                                        FrameId("world"), false, FrameProjectionModel::Fisheye);
        auto state = FramePinholeNumericState::fromModel(makeModel(def));
        PT_EXPECT_FALSE(state.imageToImagingLocus({80, 0}));
        state.setDistortion({0.01});
        PT_EXPECT_TRUE(state.imageToImagingLocus({80, 0}));
        auto calibration = state.calibration();
        calibration.k1 = -1;
        state.setCalibration(calibration);
        PT_EXPECT_FALSE(state.imageToImagingLocus({80, 0}));
    }

    PT_TEST(FrameMotion, EnforcesPrecisionAndIterationBudget)
    {
        CameraAcquisitionState acquisition;
        acquisition.rollingShutterMode = RollingShutterMode::Full;
        acquisition.rollingShutter.translation = {0, 0.06, 0};
        const auto camera = motionCamera(acquisition);
        const GroundCoordinate ground{FrameId("world"), {0.25, 0.1, 1.0}};
        PT_EXPECT_EQ(camera.groundToImage(ground, {1e-7, 1}).errorCode(), CameraErrorCode::NonConvergence);
        const auto result = camera.groundToImage(ground);
        PT_ASSERT_TRUE(result);
        PT_EXPECT_NEAR(result.value().image.line, 175.0, 1.3e-7);
        const auto check = camera.groundToImageAtLine(ground, result.value().image.line);
        PT_ASSERT_TRUE(check);
        PT_EXPECT_LE(std::abs(result.value().image.line - check.value().image.line),
                  result.achievedPrecisionPixels() + 1e-12);
        PT_EXPECT_LE(result.achievedPrecisionPixels(), 1e-7);
    }

    PT_TEST(FrameMotion, PreservesLocalMotionWhenChangingAxes)
    {
        CameraAcquisitionState acquisition;
        acquisition.rollingShutterMode = RollingShutterMode::Full;
        acquisition.rollingShutter.translation = {0.05, -0.01, 0.02};
        acquisition.rollingShutter.rotationVector = {0.004, 0.003, 0.001};
        const auto camera = motionCamera(acquisition, true);
        const GroundCoordinate ground{FrameId("world"), {0.25, -0.1, -1}};
        const auto original = camera.groundToImage(ground);
        PT_ASSERT_TRUE(original);
        const auto normalized = camera.normalizedForPositiveDepth(CameraDefinitionId("new"), CameraInstanceId("new"));
        const auto numeric = FramePinholeNumericState::fromModel(camera).normalizedForPositiveDepth();
        for (const auto& result : {normalized.groundToImage(ground), numeric.groundToImage(ground)})
        {
            PT_ASSERT_TRUE(result);
            PT_EXPECT_NEAR(result.value().image.sample, original.value().image.sample, 1e-9);
            PT_EXPECT_NEAR(result.value().image.line, original.value().image.line, 1e-9);
        }
    }

    PT_TEST(FrameMotion, WrapsPanoramaResidualAcrossLongitudeSeam)
    {
        for (auto kind : {FrameProjectionModel::Spherical, FrameProjectionModel::Cylindrical})
        {
            const double f = 500.0 / std::acos(-1.0);
            const auto definition =
                FramePinholeDefinition::create(CameraDefinitionId("panorama"), FrameIntrinsics{f, f, 500, 300}, {},
                                               PixelConvention::PixelCenter, FrameId("world"), false, kind);
            auto left = FramePinholeNumericState::fromModel(makeModel(definition));
            auto right = left;
            auto pose = right.pose();
            pose.center[1] = 1;
            right.setPose(pose);
            auto a = left.groundToImage({FrameId("world"), {0.00001, 0, -5}});
            auto b = right.groundToImage({FrameId("world"), {-0.001, 0, -5}});
            PT_ASSERT_TRUE(a && b);
            auto hit = FramePinholeNumericState::triangulatePair(left, a.value().image, right, b.value().image);
            PT_ASSERT_TRUE(hit);
            PT_EXPECT_NEAR(hit.value().firstReprojectionPixels, 0.016075, 1e-5);
            PT_EXPECT_LT(hit.value().rmsReprojectionPixels, 0.02);
        }
    }

    PT_TEST(FramePinholeModelTest, MatchesMetashapeRollingShutterProjectionAndInverseRay)
    {
        FrameCalibration calibration;
        calibration.f = 700.0;
        calibration.cx = 400.0;
        calibration.cy = 300.0;
        const auto definition = FramePinholeDefinition::create(
            CameraDefinitionId("rolling-definition"), calibration, PixelConvention::PixelCenter, FrameId("world"));
        CameraAcquisitionState acquisition;
        acquisition.rollingShutterMode = RollingShutterMode::Full;
        acquisition.rollingShutter.translation = {0.04, -0.025, 0.012};
        acquisition.rollingShutter.rotationVector = {0.0012, -0.0008, 0.0005};
        const FramePinholeModel model = FramePinholeModel::create(
            CameraInstanceId("rolling-instance"),
            ImageId("rolling-image"),
            definition,
            ImageSize{1000, 600},
            Pose::create(FrameId("world"), {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}),
            std::nullopt,
            acquisition);
        const GroundCoordinate ground{FrameId("world"), {0.25, -0.1, 1.0}};

        const auto projected = model.groundToImage(ground);
        PLACAMERA_ASSERT_OK(projected);
        // Keep the original five-step Metashape reference independent of the convergence policy.
        double line = 230.0;
        ImageCoordinate fifth{};
        for (int i = 0; i < 5; ++i)
        {
            const auto step = model.groundToImageAtLine(ground, line);
            PT_ASSERT_TRUE(step);
            fifth = step.value().image;
            line = fifth.line;
        }
        PT_EXPECT_NEAR(fifth.sample, 581.4944620108606, 1.0e-10);
        PT_EXPECT_NEAR(fifth.line, 226.09080567129956, 1.0e-10);

        // Converged Rodrigues projection, independently evaluated to double precision.
        PT_EXPECT_NEAR(projected.value().image.sample, 581.4944646611972, 1.1e-7);
        PT_EXPECT_NEAR(projected.value().image.line, 226.09080407586305, 1.1e-7);
        PT_ASSERT_TRUE(projected.value().positiveDepth);
        PT_EXPECT_DOUBLE_EQ(*projected.value().positiveDepth, 1.0);
        const auto at_line = model.groundToImageAtLine(ground, projected.value().image.line);
        PT_ASSERT_TRUE(at_line);
        PT_EXPECT_EQ(at_line.value().positiveDepth, projected.value().positiveDepth);
        const auto restored = model.imageToGroundAtDepth(projected.value().image, *projected.value().positiveDepth);
        PLACAMERA_ASSERT_OK(restored);
        PT_EXPECT_NEAR(restored.value().position[0], ground.position[0], 1.0e-8);
        PT_EXPECT_NEAR(restored.value().position[1], ground.position[1], 1.0e-8);
        PT_EXPECT_NEAR(restored.value().position[2], ground.position[2], 1.0e-12);

        const FramePinholeNumericState numeric = FramePinholeNumericState::fromModel(model);
        const auto numeric_projection = numeric.groundToImage(ground);
        PLACAMERA_ASSERT_OK(numeric_projection);
        PT_EXPECT_DOUBLE_EQ(numeric_projection.value().image.sample, projected.value().image.sample);
        PT_EXPECT_DOUBLE_EQ(numeric_projection.value().image.line, projected.value().image.line);
    }

    PT_TEST(FramePinholeModelTest, PreservesProjectionWhenNormalizingPositiveDepth)
    {
        BrownConradyDistortion distortion;
        distortion.radialK1 = 0.03;
        distortion.radialK2 = -0.002;
        distortion.tangentialP1 = 0.0015;
        distortion.tangentialP2 = -0.0007;
        const FramePinholeModel model = makeModel(makeDefinition(true, -1, -1, distortion));
        const GroundCoordinate ground{FrameId("world"), {0.4, -0.3, -5.0}};

        const auto original = model.groundToImage(ground);
        PLACAMERA_ASSERT_OK(original);
        const FramePinholeModel normalized = model.normalizedForPositiveDepth(
            CameraDefinitionId("definition-normalized"), CameraInstanceId("instance-normalized"));
        const auto reprojected = normalized.groundToImage(ground);
        PLACAMERA_ASSERT_OK(reprojected);
        PT_EXPECT_NEAR(reprojected.value().image.sample, original.value().image.sample, 1.0e-9);
        PT_EXPECT_NEAR(reprojected.value().image.line, original.value().image.line, 1.0e-9);
        PT_EXPECT_FALSE(normalized.pinholeDefinition().depthAxisFlipped());
    }

    PT_TEST(FramePinholeModelTest, ReportsFrameAndDomainFailuresWithoutThrowing)
    {
        const FramePinholeModel model = makeModel(makeDefinition());
        const auto mismatch = model.groundToImage(GroundCoordinate{FrameId("other"), {0.0, 0.0, 1.0}});
        PT_EXPECT_FALSE(mismatch);
        PT_EXPECT_EQ(mismatch.errorCode(), CameraErrorCode::FrameMismatch);

        const auto behind = model.groundToImage(GroundCoordinate{FrameId("world"), {0.0, 0.0, -1.0}});
        PT_EXPECT_FALSE(behind);
        PT_EXPECT_EQ(behind.errorCode(), CameraErrorCode::OutsideModelDomain);

        EvaluationOptions options;
        options.requireInsideImage = true;
        const auto outside = model.imageToImagingLocus(ImageCoordinate{-1.0, 10.0}, options);
        PT_EXPECT_FALSE(outside);
        PT_EXPECT_EQ(outside.errorCode(), CameraErrorCode::OutsideModelDomain);
    }

    PT_TEST(FramePinholeDefinitionTest, ScalesPrincipalPointAccordingToPixelConvention)
    {
        const auto center = makeDefinition(false, 1, 1, {}, PixelConvention::PixelCenter);
        const auto scaled_center = center->scaledIntrinsics(CameraDefinitionId("scaled-center"), 2.0, 3.0);
        PT_EXPECT_DOUBLE_EQ(scaled_center->intrinsics().principalX, 100.5);
        PT_EXPECT_DOUBLE_EQ(scaled_center->intrinsics().principalY, 181.0);

        const auto corner = makeDefinition(false, 1, 1, {}, PixelConvention::PixelCorner);
        const auto scaled_corner = corner->scaledIntrinsics(CameraDefinitionId("scaled-corner"), 2.0, 3.0);
        PT_EXPECT_DOUBLE_EQ(scaled_corner->intrinsics().principalX, 100.0);
        PT_EXPECT_DOUBLE_EQ(scaled_corner->intrinsics().principalY, 180.0);
    }

    PT_TEST(FramePinholeDefinitionTest, RejectsInvalidIntrinsics)
    {
        FrameIntrinsics intrinsics;
        intrinsics.focalX = -1.0;
        intrinsics.focalY = 100.0;
        PT_EXPECT_THROW(FramePinholeDefinition::create(
                         CameraDefinitionId("invalid"), intrinsics, {}, PixelConvention::PixelCenter, FrameId("world")),
                     CameraValidationError);

        FrameCalibration calibration;
        calibration.f = 100.0;
        PT_EXPECT_THROW(FramePinholeDefinition::create(CameraDefinitionId("invalid-fisheye-axis"),
                                                    calibration,
                                                    PixelConvention::PixelCenter,
                                                    FrameId("world"),
                                                    true,
                                                    1.0,
                                                    1,
                                                    1,
                                                    FrameProjectionModel::Fisheye),
                     CameraValidationError);
    }

} // namespace
