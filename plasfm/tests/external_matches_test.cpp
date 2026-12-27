#include "plasfm/plasfm.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <utility>

namespace
{
using namespace plasfm;

Problem scene(int count, int views, double baseline)
{
    Problem problem;
    const placamera::FrameId world{"synthetic"};
    const auto lens = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"shared"}, {1100, 1100, 960, 540},
        placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter, world);
    EntityId matchId = 0;
    for (int j = 0; j < views; ++j)
    {
        const EntityId id = j + 1;
        const placamera::ImageId image{std::to_string(id)};
        const auto pose = placamera::Pose::create(world, {0, 0, 0}, {1, 0, 0, 0, 1, 0, 0, 0, 1});
        problem.images.push_back({id, image, std::make_shared<const placamera::FramePinholeModel>(
            placamera::FramePinholeModel::create(placamera::CameraInstanceId{std::to_string(id)},
                image, lens, placamera::ImageSize{1920, 1080}, pose))});
        const double cx = j == 2 ? 0.9 : baseline * j;
        const double cy = j == 2 ? 0.1 : 0.0;
        for (int i = 0; i < count; ++i)
        {
            const double x = (37 * i % 113 - 56) / 20.0;
            const double y = (61 * i % 107 - 53) / 30.0;
            const double z = 6.0 + 4.0 * (79 * i % 101) / 100.0;
            const double u = 960 + 1100 * (x - cx) / z + 0.03 * ((13*i + 7*j + 3*i*j) % 17 - 8);
            const double v = 540 + 1100 * (y - cy) / z + 0.03 * ((7*i + 5*j + 2*i*j) % 19 - 9);
            problem.observations.push_back({EntityId(j * count + i + 1), id, 0, {u, v}, 2, {}});
        }
        for (int k = 0; k < j; ++k)
        {
            VerifiedPair pair{EntityId(k + 1), id, {}, problem.verifiedPairs.size() + 1};
            for (int i = 0; i < count; ++i)
                pair.inliers.push_back({++matchId, EntityId(k * count + i + 1), EntityId(j * count + i + 1)});
            problem.verifiedPairs.push_back(std::move(pair));
        }
    }
    return problem;
}

double pointMean(const Problem& problem, const Result& result)
{
    std::map<EntityId, placamera::RasterModelPtr> models;
    for (const auto& camera : result.cameras)
        if (camera.registered)
            models.emplace(camera.imageId, camera.model);
    double sum = 0;
    for (const auto& point : result.points)
    {
        double residual = 0;
        for (const auto id : point.observationIds)
        {
            const auto& obs = problem.observations.at(id - 1);
            const auto pixel = models.at(obs.imageId)->groundToImage(point.position).value().image;
            residual += std::hypot(pixel.sample - obs.pixel.sample, pixel.line - obs.pixel.line);
        }
        sum += residual / point.observationIds.size();
    }
    return sum / result.points.size();
}

void dump(const Result& result, std::ostream& out)
{
    out << std::setprecision(17);
    for (const auto& c : result.cameras)
    {
        out << "camera " << c.imageId << ' ' << c.registered;
        if (c.pose)
        {
            for (auto x : c.pose->center) out << ' ' << x;
            for (auto x : c.pose->cameraToWorldRotation) out << ' ' << x;
        }
        out << '\n';
    }
    for (const auto& p : result.points)
    {
        out << "point " << p.id;
        for (auto x : p.position.position) out << ' ' << x;
        for (auto id : p.observationIds) out << ' ' << id;
        out << '\n';
    }
}

Options settings()
{
    Options options;
    options.numericBackend = NumericBackend::Cpu;
    options.enableBundlePointFilter = true;
    options.quality.maximumPointMeanPixels = 1.5;
    return options;
}

Problem asTracks(Problem problem)
{
    auto graph = buildTrackGraph(problem.observations, problem.verifiedPairs);
    assert(graph.succeeded());
    problem.tracks = std::move(graph.tracks);
    problem.observations.clear();
    problem.verifiedPairs.clear();
    return problem;
}

const placamera::FramePinholeModel& frame(const placamera::RasterModelPtr& model)
{
    return dynamic_cast<const placamera::FramePinholeModel&>(*model);
}

auto calibration(const placamera::RasterModelPtr& model)
{
    return placamera::FramePinholeNumericState::fromModel(frame(model)).calibration();
}

void checkQualityPolicy()
{
    const auto input = scene(120, 2, 0.1);
    auto options = settings();
    options.quality.retryVerifiedPairs = false;
    auto rejected = run(input, options);
    assert(rejected.status == Status::QualityRejected && !rejected.quality.accepted);
    assert(rejected.attempts.size() == 1 && rejected.attempts.front().selected);
    assert(rejected.quality.registeredCameras == 2);
    assert(std::abs(rejected.quality.pointMeanPixels - pointMean(input, rejected)) < 1e-9);
    assert(rejected.quality.pointMeanPixels > 3);

    options.quality.retryVerifiedPairs = true;
    options.quality.maximumPointMeanPixels = 0.01;
    rejected = run(input, options);
    assert(rejected.status == Status::QualityRejected && rejected.attempts.size() == 2);
    assert(!rejected.attempts[0].work.retry && rejected.attempts[1].work.retry);
    for (const auto& a : rejected.attempts)
    {
        assert(a.work.elapsedSeconds > 0 && a.work.initialPairs.calls == 1);
        assert(a.work.trialBundle.calls && a.work.structure.calls);
        assert(a.work.elapsedSeconds >= a.work.trialBundle.seconds + a.work.initialPairs.seconds);
    }
    for (const auto& attempt : rejected.attempts)
    {
        assert(attempt.status == Status::QualityRejected);
        assert(!attempt.quality.accepted && !attempt.quality.rejectionReasons.empty());
    }
    options = settings();
    auto shortBaseline = run(input, options);
    assert(shortBaseline.succeeded() && shortBaseline.calibrationGroups.size() == 1);
    const auto& group = shortBaseline.calibrationGroups.front();
    assert(group.confidence == FocalConfidence::Low && group.observability == FocalObservability::Weak);
    assert(std::find(group.reasons.begin(), group.reasons.end(), "short_baseline") != group.reasons.end());
    assert(std::find(group.reasons.begin(), group.reasons.end(), "few_views") != group.reasons.end());
    options.quality.maximumRelativeFocalDrift = -1;
    assert(run(input, options).status == Status::InvalidInput);
    options = settings();
    options.quality.minimumMedianParallaxDegrees = 4;
    rejected = run(input, options);
    assert(rejected.status == Status::QualityRejected);
    const auto& reasons = rejected.quality.rejectionReasons;
    assert(std::find(reasons.begin(), reasons.end(), "insufficient_parallax") != reasons.end());
    options.quality.maximumRmsPixels = std::numeric_limits<double>::quiet_NaN();
    assert(run(input, options).status == Status::InvalidInput);
}

void reportFailure(const Result& result)
{
    if (result.succeeded())
        return;
    std::cerr << "status " << static_cast<int>(result.status) << '\n';
    for (const auto& d : result.diagnostics)
        std::cerr << d.code << " " << d.message << '\n';
}

void checkCalibration()
{
    auto input = scene(120, 3, 0.5);
    // Supply a nonzero, slightly biased lens so a silent K1 adjustment is detectable.
    for (auto& image : input.images)
    {
        auto state = placamera::FramePinholeNumericState::fromModel(frame(image.camera));
        auto intrinsics = state.intrinsics();
        intrinsics.pixelPitch = 0.004 + 0.0001 * image.id;
        state.setIntrinsics(intrinsics);
        auto dist = state.distortion();
        dist.radialK1 = -0.001;
        state.setDistortion(dist);
        image.camera = state.toModel(state.instanceId(), state.definitionId()).value();
    }
    const auto before = calibration(input.images.front().camera);
    for (bool tracks : {false, true})
    {
        auto problem = tracks ? asTracks(input) : input;
        auto options = settings();
        options.initializeFromTracks = tracks;
        options.intrinsicPolicy = IntrinsicPolicy::Fixed;
        // Explicit policies take precedence over both legacy refinement flags.
        options.refineFocalDuringRegistration = options.refineSharedIntrinsics = true;
        const auto fixed = run(problem, options);
        reportFailure(fixed);
        assert(fixed.succeeded() && fixed.initialImageIds);
        assert(fixed.quality.registeredCameras == 3 && fixed.quality.pointMeanPixels < 1.5);
        assert(fixed.effectiveIntrinsicMask == plabundle::IntrinsicParameterMask{});
        for (const auto& camera : fixed.cameras)
        {
            assert(calibration(camera.model) == before);
            assert(frame(camera.model).pinholeDefinition().intrinsics().pixelPitch ==
                   frame(problem.images[camera.imageId - 1].camera).pinholeDefinition().intrinsics().pixelPitch);
        }
        if (tracks)
        {
            assert(fixed.structureHistory.size() == 3);
            assert(fixed.structureHistory[0].stage == StructureStage::Local);
            assert(fixed.structureHistory[1].stage == StructureStage::Assembled);
            assert(fixed.structureHistory[1].quality.points == fixed.assembledTrackIds.size());
            assert(fixed.structureHistory[2].selected);
            assert(fixed.structureHistory[2].quality.rmsPixels == fixed.quality.rmsPixels);
        }

        options.intrinsicPolicy = IntrinsicPolicy::Mask;
        options.intrinsicMask[static_cast<std::size_t>(plabundle::IntrinsicParameter::RadialK1)] = true;
        const auto masked = run(problem, options);
        reportFailure(masked);
        if (masked.effectiveIntrinsicMask != options.intrinsicMask)
        {
            std::cerr << "unexpected mask, tracks=" << tracks << " ";
            for (bool enabled : masked.effectiveIntrinsicMask) std::cerr << enabled;
            std::cerr << '\n';
        }
        assert(masked.succeeded() && masked.effectiveIntrinsicMask == options.intrinsicMask);
        const auto after = calibration(masked.cameras.front().model);
        assert(after.k1 != before.k1);
        for (const auto& camera : masked.cameras)
        {
            auto value = calibration(camera.model);
            assert(value == after);
            assert(frame(camera.model).pinholeDefinition().intrinsics().pixelPitch ==
                   frame(problem.images[camera.imageId - 1].camera).pinholeDefinition().intrinsics().pixelPitch);
            value.k1 = before.k1;
            assert(value == before);
        }
        assert(std::abs(masked.quality.pointMeanPixels - pointMean(input, masked)) < 1e-9);
    }
    auto options = settings();
    options.intrinsicPolicy = IntrinsicPolicy::Mask;
    options.intrinsicMask[static_cast<std::size_t>(plabundle::IntrinsicParameter::PrincipalPointX)] = true;
    assert(run(input, options).status == Status::InvalidInput);
    options.intrinsicPolicy = IntrinsicPolicy::Adaptive;
    options.poseMode = PoseMode::Unposed;
    const auto adaptive = run(asTracks(input), options);
    reportFailure(adaptive);
    assert(adaptive.succeeded() && adaptive.quality.accepted);
    assert(adaptive.attempts.front().effectiveIntrinsicMask == adaptive.effectiveIntrinsicMask);
    input.images.back().camera = scene(120, 3, 0.5).images.back().camera;
    assert(run(input, options).status == Status::InvalidInput);
}

void checkTrackRecovery()
{
    const auto problem = asTracks(scene(120, 2, 0.1));
    auto options = settings();
    options.intrinsicPolicy = IntrinsicPolicy::Fixed;
    options.initializeFromTracks = true;
    options.quality.retryFixedTracks = false;
    const auto first = run(problem, options);
    assert(!first.succeeded() && first.attempts.size() == 1);
    assert(first.quality.registeredCameras == 0 && first.quality.cameras.size() == 2);
    assert(first.quality.cameras.front().inputObservations == 120);
    options.quality.retryFixedTracks = true;
    const auto recovered = run(problem, options);
    assert(recovered.succeeded() && recovered.initialImageIds && !recovered.initialPairId);
    assert(recovered.points.size() == 120 && recovered.attempts.size() == 2);
    assert(recovered.attempts[1].method == AttemptMethod::RobustTracks && recovered.attempts[1].selected);
    assert(recovered.quality.medianParallaxDegrees < 1);
    assert(std::abs(recovered.quality.pointMeanPixels - 0.098231) < 1e-3);
    for (const auto& camera : recovered.cameras)
        assert(calibration(camera.model) == calibration(problem.images.front().camera));
    options.quality.minimumMedianParallaxDegrees = 2.0;
    const auto rejected = run(problem, options);
    assert(rejected.status == Status::QualityRejected && !rejected.quality.accepted);
}

void checkAssemblyRejection()
{
    auto problem = scene(120, 2, 0.5);
    // These tracks pass fresh triangulation but were rejected by the local
    // block. The final gate must not silently replace the accepted structure.
    std::vector<EntityId> outliers;
    for (std::size_t i = 0; i < 120; i += 24)
    {
        problem.observations[120 + i].pixel.line += 8.0;
        outliers.push_back(i + 1);
    }
    auto options = settings();
    options.poseMode = PoseMode::Unposed;
    options.intrinsicPolicy = IntrinsicPolicy::Fixed;
    const auto result = run(asTracks(problem), options);
    reportFailure(result);
    assert(result.succeeded() && result.points.size() == 115 && result.attempts.size() == 1);
    assert(result.structureHistory.size() == 2 && result.rejectedStructureStage == StructureStage::Final);
    const auto& local = result.structureHistory.front();
    const auto& assembly = result.structureHistory.back();
    assert(local.selected && !assembly.selected && local.quality.rmsPixels < 0.2);
    assert(assembly.quality.rmsPixels > 0.7 && assembly.addedTrackIds == outliers);
    assert(assembly.quality.points == 120 && assembly.removedTrackIds.empty());
    assert(result.quality.rmsPixels == local.quality.rmsPixels);
    assert(result.bundleRejections.size() == 1 && result.attempts.front().bundleRejections.size() == 1);
    const auto& rejection = result.bundleRejections.front();
    assert(rejection.refinementPass > 0 && rejection.stage == StructureStage::Final);
    assert(rejection.meanTrackRmsAfter > rejection.meanTrackRmsBefore);
    assert(rejection.totalTracks == 120 && !rejection.reason.empty());
    for (const auto& point : result.points)
        assert(std::find(outliers.begin(), outliers.end(), point.id) == outliers.end());
    for (const auto& camera : result.quality.cameras)
        assert(camera.observations == 115 && camera.inliers == 115);
}

void checkIncompleteGraph()
{
    auto problem = scene(80, 3, 0.5);
    problem.images.push_back(scene(80, 4, 0.5).images.back());
    const auto result = run(problem, settings());
    assert(result.status == Status::PartialSuccess && result.quality.accepted);
    assert(result.quality.registeredCameras == 3 && result.quality.cameras.size() == 4);
    assert(result.attempts.size() >= 2 && result.attempts.front().componentId);
    assert(result.attempts.back().method == AttemptMethod::Components);
    const auto& missing = result.quality.cameras.back();
    assert(missing.imageId == 4 && !missing.registered && missing.inputObservations == 0);
    assert(std::any_of(result.diagnostics.begin(), result.diagnostics.end(),
        [](const auto& d) { return d.code == "unregistered_image"; }));
}

void checkCancellation()
{
    const auto input = scene(80, 3, 0.5);
    Callbacks interrupt;
    int checks = 0;
    interrupt.shouldCancel = [&] { return ++checks == 3; };
    const auto graph = buildTrackGraph(input.observations, input.verifiedPairs, interrupt);
    assert(graph.cancelled && !graph.succeeded() && graph.tracks.empty());
    for (bool tracks : {false, true})
    {
        auto problem = tracks ? asTracks(input) : input;
        auto options = settings();
        options.initializeFromTracks = tracks;
        bool cancel = false;
        Callbacks callbacks;
        callbacks.shouldCancel = [&] { return std::exchange(cancel, false); };
        callbacks.onProgress = [&](Stage stage, double) {
            if (stage == Stage::Initialization)
                cancel = true;
        };
        callbacks.onWork = [](const Progress&) { assert(false && "work started after cancellation"); };
        assert(run(problem, options, callbacks).status == Status::Cancelled);
        callbacks.onProgress = {};
        for (auto stopAt : {WorkUnit::CandidatePairs, WorkUnit::Resections, WorkUnit::BundleIterations})
        {
            bool stopped = false;
            callbacks.onWork = [&](const Progress& p) {
                assert(!stopped && p.completed <= p.total);
                if (p.unit == stopAt && (stopAt != WorkUnit::BundleIterations || p.completed > 0))
                    stopped = cancel = true;
            };
            const auto result = run(problem, options, callbacks);
            assert(stopped && result.status == Status::Cancelled);
            assert(result.attempts.size() <= 1);
        }
    }
}

double distance(const placamera::Vector3& a, const placamera::Vector3& b)
{
    return std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

void checkPoseConstraints()
{
    auto input = scene(80, 3, 0.5);
    auto options = settings();
    options.intrinsicPolicy = IntrinsicPolicy::Fixed;
    const auto free = run(input, options);
    assert(free.succeeded() && free.points.size() >= 2);
    const auto& a = free.points[0];
    const auto& b = free.points[1];
    const double reference = 2 * distance(a.position.position, b.position.position);
    input.constraints.scaleBars.push_back({a.id, b.id, reference, 0.01, 1});
    const auto scaled = run(input, options);
    reportFailure(scaled);
    assert(scaled.succeeded());
    assert(std::abs(distance(scaled.points[0].position.position, scaled.points[1].position.position)
                    - reference) < 1e-8);
    assert(std::abs(scaled.quality.rmsPixels - free.quality.rmsPixels) < 1e-8);
    input.constraints.scaleBars.front().sigmaMeters = 0;
    assert(run(input, options).status == Status::InvalidInput);
    input.constraints = {};
    const placamera::Vector3 centers[] = {{0, 0, 0}, {0.5, 0, 0}, {0.9, 0.1, 0}};
    for (auto& image : input.images)
    {
        const auto& model = frame(image.camera);
        auto pose = model.pose();
        pose.center = centers[image.id - 1];
        image.camera = std::make_shared<const placamera::FramePinholeModel>(model.withPose(model.instanceId(), pose));
    }
    options.poseMode = PoseMode::Known;
    const auto known = run(input, options);
    reportFailure(known);
    assert(known.succeeded() && known.quality.pointMeanPixels < 0.5 && !known.initialImageIds);
    for (const auto& camera : known.cameras)
        assert(camera.pose && camera.pose->center == centers[camera.imageId - 1]);

    const auto& p = known.points[0];
    const auto& q = known.points[1];
    options.poseMode = PoseMode::RefineInput;
    input.constraints.fixedCameraIds = {1, 2};
    input.constraints.fixedPoints.push_back({p.id, p.position.position});
    input.constraints.pointConstraints.push_back({q.id, q.position.position, 0.01, 1});
    input.constraints.scaleBars.push_back({p.id, q.id, distance(p.position.position, q.position.position), 0.01, 1});
    plabundle::CameraPosePrior prior;
    prior.cameraCenter = centers[2];
    prior.positionSigmaMeters = 0.001;
    prior.rotationSigmaDegrees = 0.01;
    input.constraints.posePriors.push_back({3, prior});
    const auto constrained = run(input, options);
    reportFailure(constrained);
    assert(constrained.succeeded() && constrained.quality.accepted);
    assert(constrained.cameras[0].pose->center == centers[0] && constrained.cameras[1].pose->center == centers[1]);
    assert(distance(constrained.cameras[2].pose->center, centers[2]) < 0.01);
    assert(constrained.points[0].id == p.id && constrained.points[0].position.position == p.position.position);
    input.constraints.posePriors[0].imageId = 1;
    assert(run(input, options).status == Status::InvalidInput);
    input.constraints.posePriors.clear();
    input.constraints.fixedPoints.front().trackId = 999999;
    assert(run(input, options).status == Status::InvalidInput);
    options.poseMode = PoseMode::Unposed;
    assert(run(input, options).status == Status::InvalidInput);
}
} // namespace

int main(int argc, char** argv)
{
    const bool benchmark = argc == 2;
    std::ofstream out;
    if (benchmark)
        out.open(argv[1]);
    for (auto baseline : {0.1, 0.5})
    {
        const auto input = scene(120, 2, baseline);
        const auto result = run(input, settings());
        std::cout << "baseline=" << baseline << " status=" << int(result.status)
                  << " points=" << result.points.size() << " mean=" << pointMean(input, result) << std::endl;
        if (!benchmark)
        {
            assert(result.succeeded() && result.points.size() == 120);
            const bool weak = baseline == 0.1;
            assert(std::abs(pointMean(input, result) - (weak ? 0.098231 : 0.157735)) < 0.001);
            assert(result.quality.accepted && result.quality.projections == 240);
            assert(std::abs(result.quality.pointMeanPixels - pointMean(input, result)) < 1e-9);
            assert(result.initialImageIds && result.initialPairId == 1);
            assert((*result.initialImageIds)[0] == 1 && (*result.initialImageIds)[1] == 2);
            assert(result.attempts.size() == (weak ? 2 : 1) && result.attempts.back().selected);
            assert(result.attempts.back().method == (weak ? AttemptMethod::RobustPair : AttemptMethod::Original));
            if (weak)
            {
                const auto& first = result.attempts.front();
                assert(!first.selected && first.status == Status::QualityRejected);
                assert(first.quality.pointMeanPixels > 3 && !first.quality.rejectionReasons.empty());
            }
            for (const auto& camera : result.quality.cameras)
            {
                assert(camera.registered && camera.inliers == 120 && camera.observations == 120);
                assert(camera.medianPixels <= camera.p95Pixels && camera.p95Pixels < 1.0);
                assert(camera.medianParallaxDegrees == result.quality.medianParallaxDegrees);
            }
        }
    }
    for (int n : {40, 80, 120})
    {
        const auto input = scene(n, 3, 0.5);
        const auto start = std::chrono::steady_clock::now();
        const auto result = run(input, settings());
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        std::cout << "n=" << n << " seconds=" << elapsed.count() << " status=" << int(result.status)
                  << " points=" << result.points.size() << " mean=" << pointMean(input, result) << std::endl;
        if (benchmark)
            dump(result, out);
        else
            assert(result.succeeded() && result.cameras.size() == 3);
    }
    if (!benchmark)
    {
        checkQualityPolicy();
        checkCalibration();
        checkTrackRecovery();
        checkAssemblyRejection();
        checkIncompleteGraph();
        checkCancellation();
        checkPoseConstraints();
    }
    return benchmark && !out ? 1 : 0;
}
