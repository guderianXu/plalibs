#include <placamera/rpc_camera.h>

#include "result_assertions.h"

#include <cmath>
#include <memory>
#include <utility>

namespace
{

    using namespace placamera;

    std::shared_ptr<const RpcDefinition> makeDefinition(double heightCoefficient = 0.25)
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
        parameters.sampleNumerator[3] = heightCoefficient;
        parameters.sampleDenominator[0] = 1.0;
        return RpcDefinition::create(CameraDefinitionId("rpc-definition"), FrameId("wgs84-ecef"), parameters);
    }

    RpcModel makeModel(std::shared_ptr<const RpcDefinition> definition, RpcImageCorrection correction = {})
    {
        return RpcModel::create(CameraInstanceId("rpc-instance"),
                                ImageId("rpc-image"),
                                std::move(definition),
                                ImageSize{1000, 1000},
                                correction,
                                TimeReference::create(TimeScale::Utc, 100.0));
    }

    RpcModel makeGroundCorrectedModel(RpcGroundCorrection correction)
    {
        return RpcModel::createWithCorrection(CameraInstanceId("rpc-ground-instance"),
                                              ImageId("rpc-image"),
                                              makeDefinition(),
                                              ImageSize{1000, 1000},
                                              RpcCorrection::groundCoordinates(correction),
                                              TimeReference::create(TimeScale::Utc, 100.0));
    }

    PT_TEST(RpcModelTest, ProjectsAndInvertsRpc00BGeodeticCoordinates)
    {
        const RpcModel model = makeModel(makeDefinition());
        const GeodeticCoordinate ground{110.01, 19.98, 1300.0};
        const auto projected = model.groundToImageGeodetic(ground);
        PLACAMERA_ASSERT_OK(projected);
        PT_EXPECT_NEAR(projected.value().image.sample, 675.0, 1.0e-9);
        PT_EXPECT_NEAR(projected.value().image.line, 300.0, 1.0e-9);
        PT_EXPECT_FALSE(projected.value().positiveDepth.has_value());
        PT_ASSERT_TRUE(projected.value().acquisitionTime.has_value());

        const auto restored = model.imageToGroundAtHeight(projected.value().image, ground.heightMeters);
        PLACAMERA_ASSERT_OK(restored);
        PT_EXPECT_LT(restored.achievedPrecisionPixels(), 1.0e-7);
        PT_EXPECT_NEAR(restored.value().longitudeDegrees, ground.longitudeDegrees, 1.0e-12);
        PT_EXPECT_NEAR(restored.value().latitudeDegrees, ground.latitudeDegrees, 1.0e-12);
        PT_EXPECT_DOUBLE_EQ(restored.value().heightMeters, ground.heightMeters);
    }

    PT_TEST(RpcModelTest, UsesCartesianGroundFrameThroughRasterModelContract)
    {
        const RpcModel rpc_model = makeModel(makeDefinition());
        const GeodeticCoordinate geodetic{110.01, 19.98, 1300.0};
        const auto cartesian = geodeticToCartesian(geodetic, rpc_model.rpcDefinition().ellipsoid());
        PLACAMERA_ASSERT_OK(cartesian);

        const RasterModel& model = rpc_model;
        const auto projected = model.groundToImage(GroundCoordinate{FrameId("wgs84-ecef"), cartesian.value()});
        PLACAMERA_ASSERT_OK(projected);
        PT_EXPECT_NEAR(projected.value().image.sample, 675.0, 1.0e-6);
        PT_EXPECT_NEAR(projected.value().image.line, 300.0, 1.0e-6);
        PT_EXPECT_FALSE(model.capabilities().contains(CapabilityKind::StaticPose));

        const auto locus = model.imageToImagingLocus(projected.value().image);
        PLACAMERA_ASSERT_OK(locus);
        PT_EXPECT_EQ(locus.value().origin.frame, FrameId("wgs84-ecef"));
        const double norm =
            std::hypot(locus.value().direction[0], std::hypot(locus.value().direction[1], locus.value().direction[2]));
        PT_EXPECT_NEAR(norm, 1.0, 1.0e-12);
    }

    PT_TEST(RpcModelTest, AppliesPerImageAffineCorrection)
    {
        RpcImageCorrection correction;
        correction.sampleOffsetPixels = 2.0;
        correction.sampleSamplePixels = 3.0;
        correction.sampleLinePixels = -4.0;
        correction.lineOffsetPixels = -1.0;
        correction.lineSamplePixels = 5.0;
        correction.lineLinePixels = 2.0;
        const RpcModel model = makeModel(makeDefinition(), correction);

        const auto projected = model.groundToImageGeodetic({110.01, 19.98, 1300.0});
        PLACAMERA_ASSERT_OK(projected);
        PT_EXPECT_NEAR(projected.value().image.sample, 678.325, 1.0e-9);
        PT_EXPECT_NEAR(projected.value().image.line, 299.475, 1.0e-9);
    }

    PT_TEST(RpcModelTest, ProvidesAnalyticGeodeticJacobianIncludingCorrection)
    {
        RpcImageCorrection correction;
        correction.sampleSamplePixels = 3.0;
        correction.sampleLinePixels = -4.0;
        correction.lineSamplePixels = 5.0;
        correction.lineLinePixels = 2.0;
        const RpcModel model = makeModel(makeDefinition(), correction);
        const GeodeticCoordinate ground{110.01, 19.98, 1300.0};
        const auto jacobian = model.groundToImageJacobian(ground);
        PLACAMERA_ASSERT_OK(jacobian);

        PT_EXPECT_NEAR(jacobian.value().sample[0], 10030.0, 1.0e-8);
        PT_EXPECT_NEAR(jacobian.value().sample[1], -40.0, 1.0e-8);
        PT_EXPECT_NEAR(jacobian.value().sample[2], 0.25075, 1.0e-10);
        PT_EXPECT_NEAR(jacobian.value().line[0], 50.0, 1.0e-8);
        PT_EXPECT_NEAR(jacobian.value().line[1], 10020.0, 1.0e-8);
        PT_EXPECT_NEAR(jacobian.value().line[2], 0.00125, 1.0e-10);
    }

    PT_TEST(RpcModelTest, AnalyticJacobianMatchesFiniteDifferenceForRationalTerms)
    {
        RpcParameters parameters = makeDefinition()->parameters();
        parameters.sampleDenominator[1] = 0.02;
        parameters.lineDenominator[2] = -0.01;
        const auto definition = RpcDefinition::create(
            CameraDefinitionId("rational-rpc-definition"), FrameId("wgs84-ecef"), parameters);
        const RpcModel model = makeModel(definition);
        const GeodeticCoordinate ground{110.01, 19.98, 1300.0};
        const auto analytic = model.groundToImageJacobian(ground);
        PLACAMERA_ASSERT_OK(analytic);

        const std::array<double, 3> steps{{1.0e-6, 1.0e-6, 1.0e-2}};
        for (int axis = 0; axis < 3; ++axis)
        {
            GeodeticCoordinate plus = ground;
            GeodeticCoordinate minus = ground;
            if (axis == 0)
            {
                plus.longitudeDegrees += steps[axis];
                minus.longitudeDegrees -= steps[axis];
            }
            else if (axis == 1)
            {
                plus.latitudeDegrees += steps[axis];
                minus.latitudeDegrees -= steps[axis];
            }
            else
            {
                plus.heightMeters += steps[axis];
                minus.heightMeters -= steps[axis];
            }
            const auto plus_image = model.groundToImageGeodetic(plus);
            const auto minus_image = model.groundToImageGeodetic(minus);
            PLACAMERA_ASSERT_OK(plus_image);
            PLACAMERA_ASSERT_OK(minus_image);
            PT_EXPECT_NEAR(analytic.value().sample[axis],
                        (plus_image.value().image.sample - minus_image.value().image.sample) /
                            (2.0 * steps[axis]),
                        axis == 2 ? 1.0e-8 : 1.0e-4);
            PT_EXPECT_NEAR(analytic.value().line[axis],
                        (plus_image.value().image.line - minus_image.value().image.line) /
                            (2.0 * steps[axis]),
                        axis == 2 ? 1.0e-8 : 1.0e-4);
        }
    }

    PT_TEST(RpcModelTest, AppliesPhysicalGroundDomainAffineCorrection)
    {
        RpcGroundCorrection correction;
        correction.sampleOffsetPixels = 1.0;
        correction.lineOffsetPixels = -2.0;
        correction.sampleLongitudePixelsPerDegree = 10.0;
        correction.sampleLatitudePixelsPerDegree = 20.0;
        correction.sampleHeightPixelsPerMeter = 0.001;
        correction.lineLongitudePixelsPerDegree = -5.0;
        correction.lineLatitudePixelsPerDegree = 4.0;
        correction.lineHeightPixelsPerMeter = 0.002;
        const RpcModel model = makeGroundCorrectedModel(correction);

        const GeodeticCoordinate ground{110.01, 19.98, 1300.0};
        const auto projected = model.groundToImageGeodetic(ground);
        PLACAMERA_ASSERT_OK(projected);
        PT_EXPECT_NEAR(projected.value().image.sample, 676.0, 1.0e-9);
        PT_EXPECT_NEAR(projected.value().image.line, 298.47, 1.0e-9);

        const auto restored = model.imageToGroundAtHeight(projected.value().image, ground.heightMeters);
        PLACAMERA_ASSERT_OK(restored);
        PT_EXPECT_NEAR(restored.value().longitudeDegrees, ground.longitudeDegrees, 3.0e-12);
        PT_EXPECT_NEAR(restored.value().latitudeDegrees, ground.latitudeDegrees, 3.0e-12);
    }

    PT_TEST(RpcModelTest, KeepsCorrectionDomainsDistinctDuringAccessAndOptimization)
    {
        RpcGroundCorrection correction;
        correction.sampleLongitudePixelsPerDegree = 10.0;
        const RpcModel model = makeGroundCorrectedModel(correction);
        PT_EXPECT_EQ(model.correctionDomain(), RpcCorrectionDomain::GroundCoordinates);
        PT_EXPECT_EQ(model.normalizedImageCorrection(), nullptr);
        PT_ASSERT_NE(model.groundCorrection(), nullptr);
        PT_EXPECT_THROW(static_cast<void>(model.imageCorrection()), CameraValidationError);

        const OptimizationLayout layout = model.optimizationLayout();
        PT_ASSERT_TRUE(layout.isValid());
        PT_EXPECT_EQ(layout.parameterCount(), 8U);
        OptimizationUpdate update{CameraInstanceId("updated-ground"), std::nullopt, std::vector<double>(8, 0.0)};
        update.delta[2] = 2.5;
        const auto updated_base = model.withOptimizationUpdate(update);
        PLACAMERA_ASSERT_OK(updated_base);
        const auto* updated = dynamic_cast<const RpcModel*>(updated_base.value().get());
        PT_ASSERT_NE(updated, nullptr);
        PT_ASSERT_NE(updated->groundCorrection(), nullptr);
        PT_EXPECT_DOUBLE_EQ(updated->groundCorrection()->sampleLongitudePixelsPerDegree, 12.5);
        PT_EXPECT_EQ(updated->correctionDomain(), RpcCorrectionDomain::GroundCoordinates);
    }

    PT_TEST(RpcModelTest, SupportsCustomSphericalReferenceBodies)
    {
        const ReferenceEllipsoid moon{1737400.0, 0.0};
        const GeodeticCoordinate expected{35.0, -22.0, 1250.0};
        const auto cartesian = geodeticToCartesian(expected, moon);
        PLACAMERA_ASSERT_OK(cartesian);
        const auto restored = cartesianToGeodetic(cartesian.value(), moon);
        PLACAMERA_ASSERT_OK(restored);
        PT_EXPECT_NEAR(restored.value().longitudeDegrees, expected.longitudeDegrees, 1.0e-12);
        PT_EXPECT_NEAR(restored.value().latitudeDegrees, expected.latitudeDegrees, 1.0e-12);
        PT_EXPECT_NEAR(restored.value().heightMeters, expected.heightMeters, 1.0e-8);
    }

    PT_TEST(RpcModelTest, ReportsFrameMismatchAndRejectsInvalidDefinition)
    {
        const RpcModel model = makeModel(makeDefinition());
        const auto mismatch = model.groundToImage(GroundCoordinate{FrameId("other"), {6378137.0, 0.0, 0.0}});
        PT_EXPECT_FALSE(mismatch);
        PT_EXPECT_EQ(mismatch.errorCode(), CameraErrorCode::FrameMismatch);

        RpcParameters invalid;
        PT_EXPECT_THROW(RpcDefinition::create(CameraDefinitionId("invalid"), FrameId("wgs84-ecef"), invalid),
                     CameraValidationError);
    }

} // namespace
