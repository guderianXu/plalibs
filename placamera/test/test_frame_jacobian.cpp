#include <placamera/frame_camera.h>
#include <placamera/frame_numeric_state.h>

#include "result_assertions.h"

#include <array>
#include <cstddef>
#include <vector>

namespace
{
    using namespace placamera;
    using Model = FrameProjectionModel;

    struct ProjectionCase
    {
        Model model;
        FrameProjectionParameters shape;
    };

    constexpr ProjectionCase Cases[] = {
        {Model::Perspective, {}},
        {Model::Fisheye, {}},
        {Model::EquidistantFisheye, {}},
        {Model::EquisolidFisheye, {}},
        {Model::Spherical, {}},
        {Model::Cylindrical, {}},
        {Model::Unified, {.xi = 0.35}},
        {Model::ExtendedUnified, {.alpha = 0.62, .beta = 1.15}},
        {Model::DoubleSphere, {.xi = -0.15, .alpha = 0.57}},
        {Model::StereographicFisheye, {}},
        {Model::OrthographicFisheye, {}},
        {Model::Fov, {.omega = -0.85}},
        {Model::Division, {.lambda = 0.18}},
    };

    constexpr EvaluationOptions Options{.desiredPrecisionPixels = 1.0e-11, .maximumIterations = 60};
    constexpr double ProjectionStep = 1.0e-5;

    bool isPanorama(Model model)
    {
        return model == Model::Spherical || model == Model::Cylindrical;
    }

    FramePinholeModel makeCamera(const ProjectionCase& test)
    {
        FrameCalibration calibration;
        calibration.f = 475.0;
        calibration.cx = 505.25;
        calibration.cy = 396.5;
        calibration.b1 = 11.0;
        calibration.b2 = -3.75;
        if (!isPanorama(test.model))
        {
            calibration.k1 = 0.055;
            calibration.k2 = -0.021;
            calibration.k3 = 0.007;
            calibration.k4 = -0.001;
            calibration.p1 = 0.008;
            calibration.p2 = -0.004;
            calibration.p3 = 0.025;
            calibration.p4 = -0.009;
        }
        const auto definition = FramePinholeDefinition::create(
            CameraDefinitionId("jacobian-definition"), calibration, PixelConvention::PixelCenter, FrameId("world"),
            false, 1.0, -1, test.model == Model::Fov ? 1 : -1, test.model, {}, test.shape);
        // A tilted camera with nonzero scan motion tests both the rotation convention and line feedback.
        const RotationMatrix rotation{9.6 / 13.0, -0.6,        4.0 / 13.0, 7.2 / 13.0, 0.8,
                                      3.0 / 13.0, -5.0 / 13.0, 0.0,        12.0 / 13.0};
        CameraAcquisitionState acquisition;
        acquisition.rollingShutterMode = RollingShutterMode::Full;
        acquisition.rollingShutterInitialized = true;
        acquisition.rollingShutter.rotationVector = {0.025, -0.018, 0.014};
        acquisition.rollingShutter.translation = {0.08, -0.045, 0.025};
        return FramePinholeModel::create(CameraInstanceId("jacobian-instance"), ImageId("jacobian-image"), definition,
                                         {1000, 800}, Pose::create(FrameId("world"), {1.0, -2.0, 0.5}, rotation),
                                         std::nullopt, acquisition);
    }

    void checkProjectionColumn(double sample, double line, const EvaluationResult<Projection>& plus,
                               const EvaluationResult<Projection>& minus)
    {
        PLACAMERA_ASSERT_OK(plus);
        PLACAMERA_ASSERT_OK(minus);
        const auto& high = plus.value().image;
        const auto& low = minus.value().image;
        PT_EXPECT_NEAR(sample, (high.sample - low.sample) / (2.0 * ProjectionStep), 3.0e-6);
        PT_EXPECT_NEAR(line, (high.line - low.line) / (2.0 * ProjectionStep), 3.0e-6);
    }

    void checkProjectionJacobian(const FramePinholeModel& camera, Vector3 position = {5.2, -0.7, 4.6})
    {
        const GroundCoordinate ground{camera.groundFrame(), position};
        const auto analytic = camera.groundToImageJacobian(ground, Options);
        PLACAMERA_ASSERT_OK(analytic);
        const auto& jac = analytic.value();
        const auto state = FramePinholeNumericState::fromModel(camera);
        const auto numeric = state.groundToImageJacobian(ground, Options);
        PLACAMERA_ASSERT_OK(numeric);
        PT_EXPECT_EQ(jac.ground, numeric.value().ground);
        PT_EXPECT_EQ(jac.pose, numeric.value().pose);
        PT_EXPECT_EQ(jac.intrinsics, numeric.value().intrinsics);
        PT_EXPECT_EQ(jac.distortion, numeric.value().distortion);
        PT_EXPECT_EQ(jac.shape, numeric.value().shape);
        PT_EXPECT_EQ(jac.rollingShutter, numeric.value().rollingShutter);
        const auto checkBlocks = [&](const auto& source) {
            const auto pose = source.poseJacobian(ground, Options);
            const auto intrinsics = source.intrinsicsJacobian(ground, Options);
            const auto distortion = source.distortionJacobian(ground, Options);
            PLACAMERA_ASSERT_OK(pose);
            PLACAMERA_ASSERT_OK(intrinsics);
            PLACAMERA_ASSERT_OK(distortion);
            PT_EXPECT_EQ(pose.value(), jac.pose);
            PT_EXPECT_EQ(intrinsics.value(), jac.intrinsics);
            PT_EXPECT_EQ(distortion.value(), jac.distortion);
        };
        checkBlocks(camera);
        checkBlocks(state);

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            PT_SCOPED_TRACE(axis);
            auto plus = ground;
            auto minus = ground;
            plus.position[axis] += ProjectionStep;
            minus.position[axis] -= ProjectionStep;
            checkProjectionColumn(jac.ground[0][axis], jac.ground[1][axis], camera.groundToImage(plus, Options),
                                  camera.groundToImage(minus, Options));
        }

        // Flatten only the columns consumed by the explicit selection, in its documented update order.
        const auto selection = FrameOptimizationSelection::all();
        const auto layout = camera.optimizationLayout(selection);
        std::vector<std::array<double, 2>> columns;
        const auto append = [&](const auto& block) {
            for (std::size_t i = 0; i < block[0].size(); ++i)
            {
                columns.push_back({block[0][i], block[1][i]});
            }
        };
        append(jac.pose);
        const auto model = camera.pinholeDefinition().projectionModel();
        if (!isPanorama(model))
        {
            append(jac.intrinsics);
            if (camera.pinholeDefinition().distortion().fixedDirection)
            {
                for (const int i : {0, 1, 2, 4, 5})
                    columns.push_back({jac.distortion[0][i], jac.distortion[1][i]});
                for (const int i : {3, 6, 7})
                {
                    PT_EXPECT_EQ(jac.distortion[0][i], 0.0);
                    PT_EXPECT_EQ(jac.distortion[1][i], 0.0);
                }
            }
            else
                append(jac.distortion);
        }
        const std::array<bool, 5> activeShape{model == Model::Unified || model == Model::DoubleSphere,
                                              model == Model::ExtendedUnified || model == Model::DoubleSphere,
                                              model == Model::ExtendedUnified, model == Model::Fov,
                                              model == Model::Division};
        for (std::size_t i = 0; i < activeShape.size(); ++i)
        {
            if (activeShape[i])
            {
                columns.push_back({jac.shape[0][i], jac.shape[1][i]});
            }
            else
            {
                PT_EXPECT_EQ(jac.shape[0][i], 0.0);
                PT_EXPECT_EQ(jac.shape[1][i], 0.0);
            }
        }
        const auto mode = camera.acquisition().rollingShutterMode;
        for (std::size_t i = 0; i < 6; ++i)
        {
            if (mode == RollingShutterMode::Full || (mode == RollingShutterMode::Regularized && (i == 3 || i == 4)))
            {
                columns.push_back({jac.rollingShutter[0][i], jac.rollingShutter[1][i]});
            }
            else
            {
                PT_EXPECT_EQ(jac.rollingShutter[0][i], 0.0);
                PT_EXPECT_EQ(jac.rollingShutter[1][i], 0.0);
            }
        }
        PT_ASSERT_EQ(columns.size(), layout.parameterCount());
        OptimizationUpdate update{CameraInstanceId("perturbed"), CameraDefinitionId("perturbed-definition"),
                                  std::vector<double>(columns.size(), 0.0)};
        for (std::size_t column = 0; column < columns.size(); ++column)
        {
            PT_SCOPED_TRACE(column);
            update.delta[column] = ProjectionStep;
            const auto plus = camera.withOptimizationUpdate(update, selection);
            PLACAMERA_ASSERT_OK(plus);
            update.delta[column] = -ProjectionStep;
            const auto minus = camera.withOptimizationUpdate(update, selection);
            PLACAMERA_ASSERT_OK(minus);
            update.delta[column] = 0.0;
            checkProjectionColumn(columns[column][0], columns[column][1], plus.value()->groundToImage(ground, Options),
                                  minus.value()->groundToImage(ground, Options));
        }
    }

    void checkBearingJacobian(const FramePinholeModel& camera, ImageCoordinate image = {321.25, 537.75})
    {
        constexpr double step = 1.0e-3;
        const auto jac = camera.imageToBearingJacobian(image, Options);
        PLACAMERA_ASSERT_OK(jac);
        const auto state = FramePinholeNumericState::fromModel(camera);
        const auto numeric = state.imageToBearingJacobian(image, Options);
        PLACAMERA_ASSERT_OK(numeric);
        PT_EXPECT_EQ(jac.value(), numeric.value());
        for (std::size_t axis = 0; axis < 2; ++axis)
        {
            PT_SCOPED_TRACE(axis);
            const double ds = axis == 0 ? step : 0.0;
            const double dl = axis == 1 ? step : 0.0;
            const auto plus = camera.imageToImagingLocus({image.sample + ds, image.line + dl}, Options);
            const auto minus = camera.imageToImagingLocus({image.sample - ds, image.line - dl}, Options);
            PLACAMERA_ASSERT_OK(plus);
            PLACAMERA_ASSERT_OK(minus);
            for (std::size_t i = 0; i < 3; ++i)
            {
                const double expected = (plus.value().direction[i] - minus.value().direction[i]) / (2.0 * step);
                PT_SCOPED_TRACE("world axis " << i);
                PT_EXPECT_NEAR(jac.value()[i][axis], expected, 1.0e-10);
            }
        }
    }

    PT_TEST(FrameJacobianTest, FixedDirectionCorrectionMatchesCentralDifferences)
    {
        FrameCalibration c;
        c.f = 1000;
        c.b1 = 200;
        c.cx = 503;
        c.cy = 398;
        c.direction = DistortionDirection::ObservedToIdeal;
        c.fixedDirection = FixedDirectionDecentering{0.7, 1.2};
        c.k1 = -0.02;
        c.k2 = 0.03;
        c.k3 = -0.01;
        c.p1 = 0.001;
        c.p2 = -0.002;
        const FrameId world("world");
        const auto definition = FramePinholeDefinition::create(CameraDefinitionId("fixed"), c,
            PixelConvention::PixelCenter, world, false, 0.01);
        const auto camera = FramePinholeModel::create(CameraInstanceId("camera"), ImageId("image"), definition,
            {1000, 800}, Pose::create(world, {}, {1, 0, 0, 0, 1, 0, 0, 0, 1}));
        checkProjectionJacobian(camera, {0.35, -0.31, 1.0});
        checkBearingJacobian(camera);
    }

    PT_TEST(FrameJacobianTest, ProjectionMatchesGroundAndSelectedOptimizationCentralDifferences)
    {
        for (const auto& test : Cases)
        {
            PT_SCOPED_TRACE(frameProjectionModelName(test.model));
            checkProjectionJacobian(makeCamera(test));
        }
    }

    PT_TEST(FrameJacobianTest, BearingMatchesWorldDirectionCentralDifferences)
    {
        for (const auto& test : Cases)
        {
            PT_SCOPED_TRACE(frameProjectionModelName(test.model));
            checkBearingJacobian(makeCamera(test));
        }
    }

    PT_TEST(FrameJacobianTest, NegativeDivisionProjectsAndDifferentiatesBehindCamera)
    {
        const auto camera = makeCamera({Model::Division, {.lambda = -1.75}});
        const GroundCoordinate rear{camera.groundFrame(), {2.9, -1.8, -0.75}};
        const auto pixel = camera.groundToImage(rear, Options);
        PLACAMERA_ASSERT_OK(pixel);
        PT_ASSERT_FALSE(pixel.value().positiveDepth);
        checkProjectionJacobian(camera, rear.position);
        checkBearingJacobian(camera, pixel.value().image);
    }

    PT_TEST(FrameJacobianTest, HandlesPinholeLimitsAndSingularBranches)
    {
        const auto world = FrameId("world");
        const auto make = [&](Model kind, FrameProjectionParameters shape) {
            FrameIntrinsics intrinsics{200.0, 200.0, 500.0, 400.0};
            intrinsics.projection = shape;
            auto lens = FramePinholeDefinition::create(CameraDefinitionId("lens"), intrinsics, {},
                                                       PixelConvention::PixelCenter, world, false, kind);
            const auto pose = Pose::create(world, {}, {1, 0, 0, 0, 1, 0, 0, 0, 1});
            return FramePinholeModel::create(CameraInstanceId("camera"), ImageId("image"), lens, {1000, 800}, pose);
        };
        const auto fov = make(Model::Fov, {});
        const auto division = make(Model::Division, {});
        const GroundCoordinate point{world, {0.5, 0, 1}};
        const auto first = fov.groundToImageJacobian(point);
        const auto second = division.groundToImageJacobian(point);
        PT_ASSERT_TRUE(first && second);
        PT_EXPECT_DOUBLE_EQ(first.value().shape[0][3], 0.0);
        PT_EXPECT_DOUBLE_EQ(second.value().shape[0][4], 25.0);
        PT_EXPECT_EQ(first.value().ground, second.value().ground);
        const auto folded = make(Model::Division, {.lambda = 1.0});
        PT_ASSERT_TRUE(folded.groundToImage(point));
        PT_EXPECT_FALSE(folded.groundToImageJacobian(point));
        PT_EXPECT_FALSE(folded.imageToBearingJacobian({700, 400}));
        const auto sphere = make(Model::Spherical, {});
        PT_EXPECT_FALSE(sphere.groundToImageJacobian({world, {0, 0, -1}}));
        PT_EXPECT_FALSE(sphere.groundToImageJacobian({world, {0, 1, 0}}));
    }

    PT_TEST(FrameJacobianTest, OpenCvInputUsesSelectedTangentialOrderAndActiveRollingColumns)
    {
        const auto base = makeCamera({Model::Perspective, {}});
        BrownConradyDistortion distortion;
        distortion.radialK1 = 0.035;
        distortion.tangentialP1 = 0.008;
        distortion.tangentialP2 = -0.004;
        const auto definition =
            FramePinholeDefinition::create(CameraDefinitionId("opencv"), base.pinholeDefinition().intrinsics(),
                                           distortion, PixelConvention::PixelCenter, base.groundFrame());
        for (const auto mode : {RollingShutterMode::Disabled, RollingShutterMode::Regularized})
        {
            PT_SCOPED_TRACE(static_cast<int>(mode));
            CameraAcquisitionState acquisition;
            acquisition.rollingShutterMode = mode;
            if (mode == RollingShutterMode::Regularized)
            {
                acquisition.rollingShutter.translation = {0.08, -0.04, 0.0};
            }
            const auto camera = FramePinholeModel::create(base.instanceId(), base.imageId(), definition,
                                                          base.imageSize(), base.pose(), std::nullopt, acquisition);
            checkProjectionJacobian(camera);
            checkBearingJacobian(camera);
        }
    }
} // namespace
