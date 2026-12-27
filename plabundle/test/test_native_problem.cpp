#include "internal/CameraState.h"
#include "internal/BundleAdjustValidation.h"

#include <plabundle/problem.h>
#include <plabundle/rig_topology.h>
#include <plabundle/solver.h>

#include <placamera/frame_camera.h>

#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <utility>
#include <vector>

namespace
{
    placamera::FramePinholeNumericState makeCamera(const char* instance,
                                                    const char* image,
                                                    double center_x)
    {
        placamera::FrameIntrinsics intrinsics;
        intrinsics.focalX = 100.0;
        intrinsics.focalY = 100.0;
        intrinsics.principalX = 50.0;
        intrinsics.principalY = 50.0;
        const placamera::FrameId world("world");
        const auto definition = placamera::FramePinholeDefinition::create(
            placamera::CameraDefinitionId("definition"), intrinsics, {}, placamera::PixelConvention::PixelCenter, world);
        const auto model = placamera::FramePinholeModel::create(
            placamera::CameraInstanceId(instance),
            placamera::ImageId(image),
            definition,
            placamera::ImageSize{100, 100},
            placamera::Pose::create(world,
                                    {center_x, 0.0, 0.0},
                                    {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0}));
        return placamera::FramePinholeNumericState::fromModel(model);
    }
}

TEST(PlaBundleNativeProblemTest, AcceptsPlaCameraNumericStates)
{
    plabundle::Problem problem;
    problem.cameras = {makeCamera("camera-0", "image-0", 0.0), makeCamera("camera-1", "image-1", 1.0)};
    problem.tracks.push_back({{0.0, 0.0, 5.0}, {{0, 50.0, 50.0, 1.0, 1.0}, {1, 30.0, 50.0, 1.0, 1.0}}});

    std::string error;
    EXPECT_TRUE(plabundle::validateProblem(problem, &error)) << error;
    const auto stats = plabundle::summarizeProblem(problem);
    EXPECT_EQ(stats.cameraCount, 2);
    EXPECT_EQ(stats.observationCount, 2);
}

TEST(PlaBundleNativeProblemTest, CalibrationMasksMustReferToActiveSensorGroups)
{
    plabundle::Problem problem;
    problem.cameras = {makeCamera("camera-0", "image-0", 0.0), makeCamera("camera-1", "image-1", 1.0)};
    problem.tracks.push_back({{0.0, 0.0, 5.0}, {{0, 50.0, 50.0, 1.0, 1.0}, {1, 30.0, 50.0, 1.0, 1.0}}});
    problem.cameraCalibrationGroupIds = {41, 73};
    problem.calibrationGroupMasks[41] = {};
    problem.calibrationGroupMasks[73][0] = true;
    std::string error;
    ASSERT_TRUE(plabundle::validateProblem(problem, &error)) << error;
    problem.calibrationGroupMasks[99][0] = true;
    EXPECT_FALSE(plabundle::validateProblem(problem, &error));
}

TEST(PlaBundleNativeProblemTest, ThreeIndependentPositionControlsNeedNoPoseAnchor)
{
    using namespace plabundle::internal;
    auto third = makeCamera("c", "3", 0.0);
    third.applyPoseDelta({0, 0, 0, 0, 1, 0});
    const std::vector<CameraState> cameras{CameraState(makeCamera("a", "1", 0.0)),
                                            CameraState(makeCamera("b", "2", 1.0)), CameraState(third)};
    const std::vector<BAObservation> obs{{0, 50, 50, 1, 1}, {1, 30, 50, 1, 1}, {2, 50, 30, 1, 1}};
    std::vector<BATrack> tracks{{{0, 0, 5}, obs}, {{1, 0, 5}, obs}, {{0, 1, 5}, obs}};
    BAOptions request, normalized;
    request.refineCameraPose = true;
    request.cameraPosePriors.resize(cameras.size());
    for (std::size_t i = 0; i < cameras.size(); ++i)
    {
        auto& p = request.cameraPosePriors[i];
        p.enabled = true;
        p.components = plabundle::PosePriorComponents::Position;
        p.cameraCenter = cameras[i].cameraCenter();
    }
    const auto check = [&] {
        return validateAndNormalizeBundleAdjustOptions(cameras, tracks, request, &normalized);
    };
    ASSERT_TRUE(check().ok);
    EXPECT_TRUE(normalized.fixedCameraIndices.empty());
    request.gaugePolicy = plabundle::GaugePolicy::RequireExplicitGauge;
    EXPECT_TRUE(check().ok);
    request.cameraPosePriors.back().cameraCenter = {2, 0, 0};
    EXPECT_FALSE(check().ok);
    request.cameraPosePriors.back().cameraCenter = cameras.back().cameraCenter();
    for (auto& t : tracks) t.observations.pop_back();
    EXPECT_FALSE(check().ok) << "an unobserved position cannot orient the network";
    request.cameraPosePriors.back().enabled = false;
    EXPECT_FALSE(check().ok);
    request.fixedTrackIndices = {0};
    EXPECT_TRUE(check().ok) << "two camera positions and one independent point";
    request.cameraPosePriors.clear();
    request.fixedTrackIndices = {0, 1, 2};
    EXPECT_TRUE(check().ok);
    tracks.back().initialPoint = {2, 0, 5};
    EXPECT_FALSE(check().ok);
    request.fixedTrackIndices.clear();
    request.enableControlPointConstraints = true;
    for (const auto& p : std::vector<placamera::Vector3>{{0, 0, 5}, {1, 0, 5}, {0, 1, 5}})
        tracks.front().controlPointConstraints.push_back({p, 0.01, 1.0});
    EXPECT_FALSE(check().ok) << "three measurements of one point are one positional anchor";
}

TEST(PlaBundleNativeProblemTest, ReferenceOnlineSchurSolvesUsingPlaMatrixSmallInverse)
{
    plabundle::Problem problem;
    const std::vector<placamera::FramePinholeNumericState> truth_cameras{makeCamera("camera-0", "image-0", 0.0),
                                                                         makeCamera("camera-1", "image-1", 1.0),
                                                                         makeCamera("camera-2", "image-2", 2.0)};
    problem.cameras = truth_cameras;
    problem.cameras[2].applyPoseDelta({0.001, -0.001, 0.0005, 0.02, -0.01, 0.005});
    problem.fixedCameraIndices = {0, 1};
    problem.gauge.policy = plabundle::GaugePolicy::RequireExplicitGauge;

    for (int index = 0; index < 24; ++index)
    {
        const std::array<double, 3> truth{{0.5 * static_cast<double>(index % 4) - 0.75,
                                           0.3 * static_cast<double>((index / 4) % 3) - 0.3,
                                           5.0 + 0.2 * static_cast<double>(index % 5)}};
        plabundle::Track track;
        track.initialPoint = {{truth[0] + 0.03, truth[1] - 0.02, truth[2] + 0.04}};
        for (int camera_index = 0; camera_index < 3; ++camera_index)
        {
            const auto& camera = truth_cameras[static_cast<std::size_t>(camera_index)];
            const placamera::GroundCoordinate ground{camera.groundFrame(), truth};
            const auto projection = camera.groundToImage(ground);
            ASSERT_TRUE(projection);
            track.observations.push_back(
                {camera_index, projection.value().image.sample, projection.value().image.line, 1.0, 1.0});
        }
        problem.tracks.push_back(std::move(track));
    }

    plabundle::SolveOptions options;
    options.backend.requested = plabundle::Backend::PlaMatrixCpu;
    options.backend.allowFallback = false;
    options.solver.useReferenceOnlineSchur = true;
    options.solver.maxIterations = 8;
    options.solver.numThreads = 1;
    options.solver.enablePointFilter = false;
    options.solver.logIterationProgress = false;
    const plabundle::Result result = plabundle::Solver().solve(problem, options);

    EXPECT_TRUE(result.plaMatrix.referenceOnlineSchurUsed) << result.backendMessage;
    EXPECT_TRUE(result.usable()) << result.backendMessage;
    EXPECT_LT(result.plaMatrix.finalCost, result.plaMatrix.initialCost);
}


TEST(PlaBundleNativeProblemTest, ComposesAndValidatesSolverRig)
{
    const std::vector cameras{makeCamera("camera-0", "image-0", 0.0),
                              makeCamera("camera-1", "image-1", 1.0)};
    plabundle::RigTopology rig;
    rig.captures.push_back({});
    rig.captures.back().rigId = 0;
    rig.captures.back().captureId = 0;
    rig.captures.back().rigCenterInWorld = {4.0, 5.0, 6.0};
    rig.sensors = {{.rigId = 0, .sensorId = 0},
                   {.rigId = 0, .sensorId = 1, .cameraCenterInRig = {2.0, 0.0, 0.0}}};
    rig.cameraBindings = {{0, 0, 0, 0}, {1, 0, 0, 1}};

    const auto composed = plabundle::composeRigCameras(cameras, rig);
    ASSERT_TRUE(composed) << composed.message();
    EXPECT_EQ(composed.value()[0].pose().center, (placamera::Vector3{4.0, 5.0, 6.0}));
    EXPECT_EQ(composed.value()[1].pose().center, (placamera::Vector3{6.0, 5.0, 6.0}));
    EXPECT_EQ(composed.value()[1].imageId(), cameras[1].imageId());
    EXPECT_EQ(cameras[1].pose().center[0], 1.0);

    auto overflowing = rig;
    overflowing.captures[0].rigCenterInWorld[0] = std::numeric_limits<double>::max();
    overflowing.sensors[1].cameraCenterInRig[0] = std::numeric_limits<double>::max();
    EXPECT_FALSE(plabundle::composeRigCameras(cameras, overflowing));

    rig.cameraBindings[1].cameraIndex = 0;
    EXPECT_FALSE(plabundle::validateRigTopology(rig, cameras.size()));
}

TEST(PlaBundleNativeProblemTest, DifferentiatesNativeCalibrationParameters)
{
    const plabundle::internal::CameraState camera(makeCamera("camera", "image", 0.0));
    const std::array<double, 3> point{1.0, 0.5, 5.0};
    plabundle::internal::ProjectionLinearization fixed;
    plabundle::internal::ProjectionLinearization active;
    ASSERT_TRUE(camera.linearize(point, 60.0, false, &fixed));
    ASSERT_TRUE(camera.linearize(point, 60.0, true, &active));

    EXPECT_EQ(fixed.projection.pixel, active.projection.pixel);
    EXPECT_EQ(fixed.cameraPointJacobian, active.cameraPointJacobian);
    EXPECT_NEAR(active.cameraPointJacobian[0], 20.0, 1e-7);
    EXPECT_NEAR(active.parameterJacobian[0], 0.2, 1e-7);
    EXPECT_NEAR(active.parameterJacobian[4], 1.0, 1e-7); // d(sample)/d(k1)
    EXPECT_NEAR(active.parameterJacobian[plabundle::internal::kCameraParameterCount + 4], 0.5, 1e-7);
    EXPECT_EQ(fixed.parameterJacobian[4], 0.0);
}
