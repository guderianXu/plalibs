#include "grouped_scene.hpp"

#include <algorithm>
#include <iostream>

namespace
{
using namespace test_scene;
using V = placamera::Vector3;

V survey(const V& x)
{
    return {5000 - 2.5*x[1], 1200 + 2.5*x[0], 107 + 2.5*x[2]};
}

void compare(const V& a, const V& b)
{
    check(std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 1e-5, "wrong survey transform");
}

void test()
{
    const auto input = scene(true, false);
    Options options;
    options.poseMode = PoseMode::Unposed;
    options.intrinsicPolicy = IntrinsicPolicy::Fixed;
    const auto network = run(input, options);
    check(network.succeeded(), "free network failed");
    const placamera::FrameId world{"survey_m"};
    Constraints gcps, gnss;
    for (std::size_t i = 0; i < 5; ++i)
    {
        const auto& p = network.points.at(i);
        if (i == 0)
            gcps.fixedPoints.push_back({p.id, survey(p.position.position)});
        else
            gcps.pointConstraints.push_back({p.id, survey(p.position.position), 0.01, 2});
        const auto& camera = network.cameras.at(i);
        plabundle::CameraPosePrior prior;
        prior.components = plabundle::PosePriorComponents::Position;
        prior.cameraCenter = survey(camera.pose->center);
        prior.positionSigmaMeters = 0.01;
        gnss.posePriors.push_back({camera.imageId, prior});
    }

    for (const auto& controls : {gcps, gnss})
    {
        const auto aligned = alignFreeNetwork(input, network, controls, world);
        check(aligned.succeeded() && aligned.references.size() == 5, "alignment failed");
        check(std::abs(aligned.fit.transform.scale - 2.5) < 1e-8, "wrong absolute scale");
        check(aligned.aligned->pointSeeds.size() == network.points.size(), "missing transformed seeds");
        check(aligned.aligned->images.front().camera->groundFrame() == world, "free frame leaked");
        check(run(*aligned.aligned, options).status == Status::InvalidInput, "world reseeded in arbitrary gauge");
        auto adjustedOptions = options;
        adjustedOptions.poseMode = PoseMode::RefineInput;
        const auto result = run(*aligned.aligned, adjustedOptions);
        if (!result.succeeded())
            for (const auto& d : result.diagnostics) std::cerr << d.code << " " << d.message << '\n';
        check(result.succeeded() && result.quality.rmsPixels < 1e-3, "controlled BA failed");
        for (std::size_t i = 0; i < result.cameras.size(); ++i)
        {
            check(result.cameras[i].pose->frame == world, "world camera frame lost");
            compare(result.cameras[i].pose->center, survey(network.cameras[i].pose->center));
        }
        for (std::size_t i = 0; i < result.points.size(); ++i)
        {
            check(result.points[i].position.frame == world, "world point frame lost");
            compare(result.points[i].position.position, survey(network.points[i].position.position));
        }
    }
    // Alignment gives a starting pose. With a full positional datum the
    // first camera is an ordinary weighted unknown, never an implicit anchor.
    auto weightedStart = alignFreeNetwork(input, network, gnss, world);
    check(weightedStart.succeeded(), "missing prior-constrained starting model");
    auto& start = *weightedStart.aligned;
    auto& firstView = start.images.front();
    auto perturbed = placamera::FramePinholeNumericState::fromModel(dynamic_cast<const Frame&>(*firstView.camera));
    perturbed.applyPoseDelta({0.0001, 0, 0, 0.02, -0.01, 0});
    firstView.camera = perturbed.toModel(perturbed.instanceId(), perturbed.definitionId()).value();
    auto refine = options;
    refine.poseMode = PoseMode::RefineInput;
    const auto adjusted = run(start, refine);
    check(adjusted.succeeded(), "pose-prior refinement was rejected");
    const auto& recovered = adjusted.cameras.front().pose->center;
    const auto& target = gnss.posePriors.front().prior.cameraCenter;
    check(std::hypot(recovered[0] - target[0], recovered[1] - target[1], recovered[2] - target[2]) < 0.001,
          "position priors silently fixed the first camera");

    auto verified = input;
    asPairs(verified);
    const auto paired = run(verified, options);
    const auto fromMatches = alignFreeNetwork(verified, paired, gnss, world);
    if (!fromMatches.succeeded())
    {
        for (const auto& d : paired.diagnostics) std::cerr << d.code << " " << d.message << '\n';
        for (const auto& d : fromMatches.diagnostics) std::cerr << d.code << " " << d.message << '\n';
    }
    check(fromMatches.succeeded(), "verified matches did not resolve control membership");
    check(fromMatches.aligned->observations.empty() && fromMatches.aligned->verifiedPairs.empty() &&
          fromMatches.aligned->tracks.size() == paired.points.size(), "raw observations leaked into controlled BA");
    for (std::size_t i = 0; i < paired.points.size(); ++i)
    {
        const auto& track = fromMatches.aligned->tracks[i];
        check(track.id == paired.points[i].id && track.observations.size() == paired.points[i].observationIds.size(),
              "changed retained track membership");
    }
    Callbacks cancel;
    cancel.shouldCancel = [] { return true; };
    check(alignFreeNetwork(input, network, gcps, world, {}, cancel).status == Status::Cancelled,
          "alignment ignored cancellation");
    auto wrong = input;
    wrong.tracks.front().observations.front().id += 50000;
    check(!alignFreeNetwork(wrong, network, gcps, world).aligned, "mismatched free-network measurements accepted");
    auto weak = gcps;
    weak.pointConstraints.back().weight = 1e-9;
    weak.pointConstraints.back().point[1] += 2;
    const auto weighted = alignFreeNetwork(input, network, weak, world);
    check(weighted.succeeded(), "weighted control fit failed");
    compare(weighted.fit.transform.apply(network.points.front().position.position),
            survey(network.points.front().position.position));
    WorldAlignmentOptions gate;
    gate.maximumResidualMeters = 0.05;
    check(!alignFreeNetwork(input, network, weak, world, gate).aligned, "control residual gate bypassed");
    auto bad = gnss;
    bad.posePriors.resize(2);
    check(!alignFreeNetwork(input, network, bad, world).aligned, "two positions do not fix orientation");
    bad = gnss;
    for (auto& pr : bad.posePriors)
        pr.prior.components = plabundle::PosePriorComponents::Rotation;
    check(!alignFreeNetwork(input, network, bad, world).aligned, "rotation-only priors supplied scale");
    bad = gnss;
    for (auto& pr : bad.posePriors)
        pr.prior.cameraCenter = {double(pr.imageId), 1, 0};
    check(!alignFreeNetwork(input, network, bad, world).aligned, "collinear centers accepted");
    bad = gcps;
    bad.fixedPoints[0].trackId = 1234567;
    check(!alignFreeNetwork(input, network, bad, world).aligned, "missing GCP silently dropped");
    auto split = network;
    split.components.push_back({99, {}, {}});
    check(!alignFreeNetwork(input, split, gcps, world).aligned, "mixed coordinate systems accepted");
    check(network.cameras.front().pose->frame != world, "original free network was mutated");
}
}

int main()
{
    try { test(); }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
