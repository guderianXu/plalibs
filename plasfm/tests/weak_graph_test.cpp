#include "grouped_scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

namespace
{
using namespace plasfm;
using Ids = std::set<EntityId>;

void check(bool ok, const char* message)
{
    if (!ok)
        throw std::runtime_error(message);
}

enum class Bridge { SharedDepth, TwoViewOnly, None, Inconsistent, Chain, ChainWithPending, Collinear,
                    Directional, Rotated, WithoutCheck, BadCheck, RepeatedChecks, SeenChecks, OnePartner, OneSided };

Problem blocks(Bridge bridge)
{
    Problem problem;
    const placamera::FrameId world{"free"};
    const auto lens = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"shared"}, {1100, 1100, 960, 540},
        placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter, world);
    const EntityId count = bridge == Bridge::ChainWithPending ? 10 : bridge == Bridge::Chain ? 9 : 6;
    for (EntityId i = 1; i <= count; ++i)
    {
        const placamera::ImageId image{std::to_string(i)};
        const auto pose = placamera::Pose::create(world, {0, 0, 0}, {1,0,0,0,1,0,0,0,1});
        problem.images.push_back({i, image, std::make_shared<const placamera::FramePinholeModel>(
            placamera::FramePinholeModel::create(placamera::CameraInstanceId{std::to_string(i)},
                image, lens, placamera::ImageSize{1920,1080}, pose))});
    }

    EntityId next = 1;
    const auto add = [&](int i, const Ids& views, bool mismatch = false) {
        TrackInput track{problem.tracks.size() + 1, {}};
        for (auto id : views)
        {
            const int k = mismatch && id > 3 ? i + 23 : i;
            const double x = (37 * k % 113 - 56) / 23.0;
            const bool line = bridge == Bridge::Collinear && i >= 304;
            const double y = line ? 0.3 * x + 0.00001 * (k % 2) : (61 * k % 107 - 53) / 31.0;
            const double z = line ? 7.1 : 6 + 4.0 * (79 * k % 101) / 100;
            const double cx = (double(id) - 3.5) * 0.48;
            const double cy = id % 3 == 2 ? -0.18 : 0.1;
            const double yaw = bridge == Bridge::Rotated ? 0.045 * (double(id) - 3.5) : 0;
            const double dx = std::cos(yaw) * (x - cx) + std::sin(yaw) * z;
            const double dz = std::cos(yaw) * z - std::sin(yaw) * (x - cx);
            track.observations.push_back({next++, id, track.id,
                {960 + 1100 * dx / dz, 540 + 1100 * (y - cy) / dz}, 1, {}});
        }
        problem.tracks.push_back(std::move(track));
    };
    for (int i = 0; i < 126; ++i) add(i, {1,2,3});
    for (int i = 0; i < 87; ++i) add(i + 126, {4,5,6});
    // Four non-collinear 3D anchors including a check beyond the minimum
    // Sim(3) triple, but too few to register any single camera by resection.
    if (bridge == Bridge::Chain || bridge == Bridge::ChainWithPending)
    {
        for (int i = 0; i < 70; ++i) add(i + 213, {7,8,9});
        for (int i = 0; i < 2; ++i) add(i + 404, {1,2,3,4,5,6});
        for (int i = 0; i < 2; ++i) add(i + 406, {1,2,3,7,8,9});
        for (int i = 0; i < 4; ++i) add(i + 408, {4,5,6,7,8,9});
        if (bridge == Bridge::ChainWithPending)
        {
            for (int i = 0; i < 3; ++i) add(i + 416, {1,2,3,10});
            for (int i = 0; i < 3; ++i) add(i + 419, {4,5,6,10});
        }
    }
    if (bridge == Bridge::SharedDepth || bridge == Bridge::Inconsistent || bridge == Bridge::Collinear)
        for (int i = 0; i < 4; ++i) add(304 + i, {1,2,3,4,5,6}, bridge == Bridge::Inconsistent && i == 3);
    if (bridge == Bridge::Directional || bridge == Bridge::Rotated || bridge == Bridge::WithoutCheck ||
        bridge == Bridge::BadCheck || bridge == Bridge::OneSided || bridge == Bridge::SeenChecks ||
        bridge == Bridge::RepeatedChecks || bridge == Bridge::OnePartner)
    {
        // Track depths are available on one side only. No common 3D anchor.
        // The larger primary model cannot register camera 6 from four tracks.
        for (int i = 0; i < 12; ++i) add(510 + i, {1,4,5,6});
        if (bridge != Bridge::OneSided)
            for (int i = 0; i < 4; ++i) add(530 + i, {1,2,3,6});
        // Hold these out of the fit AND joint BA. Only the test of epipolar
        // consistency, depth and angle across the two seams can use them.
        if (bridge != Bridge::WithoutCheck)
            for (int i = 0; i < 12; ++i)
            {
                const int k = bridge == Bridge::RepeatedChecks ? 0 : i;
                const int partner = bridge == Bridge::OnePartner ? 0 : i % 2;
                add(bridge == Bridge::SeenChecks ? i : 560 + k, {1, EntityId(4 + partner)}, bridge == Bridge::BadCheck);
                add(bridge == Bridge::SeenChecks ? i + 126 : 580 + k, {EntityId(2 + partner),6}, bridge == Bridge::BadCheck);
            }
    }
    if (bridge == Bridge::TwoViewOnly)
        for (int i = 0; i < 12; ++i) add(304 + i, {3,4});
    return problem;
}

Ids registered(const Result& r)
{
    Ids ids;
    for (const auto& c : r.cameras)
        if (c.registered && c.pose)
            ids.insert(c.imageId);
    return ids;
}

void testSeedFailure()
{
    auto problem = blocks(Bridge::None);
    problem.images.erase(problem.images.begin() + 2, problem.images.end());
    problem.tracks.resize(126);
    for (int i = 0; i < 126; ++i)
    {
        auto& obs = problem.tracks[i].observations;
        obs.resize(2);
        const double z = 6 + 4.0 * (79 * i % 101) / 100;
        obs[1].pixel = {obs[0].pixel.sample - 1100 * 0.035 / z, obs[0].pixel.line};
    }
    Options options;
    options.initializeFromTracks = true;
    options.intrinsicPolicy = IntrinsicPolicy::Fixed;
    options.quality.retryFixedTracks = false;
    const auto shortBaseline = run(problem, options);
    check(shortBaseline.status == Status::Failed && shortBaseline.registrationFailures.size() == 2,
          "short seed returned unsupported geometry");
    for (const auto& f : shortBaseline.registrationFailures)
        check(f.stage == RegistrationStage::Triangulation && f.reason == "insufficient_parallax" &&
              f.positiveDepth >= 100 && f.independentCorrespondences == 0 && !f.resectionAttempted,
              "short seed did not report depth and parallax separately");
    for (auto& track : problem.tracks)
        for (auto& obs : track.observations)
            obs.pixel = {960, 540};
    const auto coincident = run(problem, options);
    check(coincident.registrationFailures.size() == 2 &&
          coincident.registrationFailures.front().reason == "insufficient_image_spread",
          "coincident measurements misreported as a PnP failure");
}

void testCrossResection()
{
    Options options;
    options.poseMode = PoseMode::Unposed;
    options.intrinsicPolicy = IntrinsicPolicy::Fixed;
    options.quality.retryFixedTracks = false;
    options.recoverComponents = true;
    for (auto kind : {Bridge::Directional, Bridge::Rotated, Bridge::WithoutCheck, Bridge::BadCheck,
                      Bridge::OneSided, Bridge::RepeatedChecks, Bridge::OnePartner, Bridge::SeenChecks})
    {
        const auto input = blocks(kind);
        auto r = run(input, options);
        check(registered(r).size() == 6 && r.componentMerges.size() == 1 &&
              r.componentMerges.front().reliablePairs == 0, "wrong directional bridge geometry");
        const auto& link = r.componentMerges.front();
        if (kind == Bridge::Directional || kind == Bridge::Rotated)
        {
            if (!r.succeeded()) std::cerr << link.reason << '\n';
            check(r.succeeded() && r.components.size() == 1 && link.reason == "verified_cross_resection",
                  "independent 2D-3D support in both directions was not recovered");
            check(r.quality.rmsPixels < 1e-3 && r.points.size() == 229 && r.quality.projections == 703,
                  "poor directional bridge fit or extra joint BA measurements");
            check(link.forwardInliers == 12 && link.reverseInliers == 4 &&
                  link.forwardImageId == 1 && link.reverseImageId == 6 &&
                  link.holdoutTracks == 24 && link.holdoutInliers == 24, "incorrect bridge counts");
            check(link.forwardCorrespondences == 12 && link.reverseCorrespondences == 4 &&
                  link.holdoutTestedBySide == std::array<std::size_t, 2>{12, 12} &&
                  link.holdoutPassedBySide == link.holdoutTestedBySide, "missing per-side checks");
            check(r.attempts.back().work.componentMerges.calls == 1 &&
                  r.attempts.back().work.resections.calls && r.attempts.back().work.finalBundle.calls &&
                  r.attempts.back().structureHistory.empty(), "missing or mixed merge work");
            for (const auto& p : r.points)
                check(p.id <= 229, "holdout used in joint BA");
        }
        else
            check(!link.accepted && r.status == Status::PartialSuccess && r.components.size() == 2,
                  "unchecked one-sided projection fixed a false similarity");
    }
}

void testExternalPairs()
{
    Options options;
    options.poseMode = PoseMode::Unposed;
    options.intrinsicPolicy = IntrinsicPolicy::Fixed;
    options.quality.maximumPointMeanPixels = 1.5;
    options.quality.inlierThresholdPixels = 2;
    options.quality.minimumInliersPerCamera = 4;
    options.recoverComponents = true;
    for (auto type : {Bridge::SharedDepth, Bridge::TwoViewOnly, Bridge::None, Bridge::Inconsistent})
    {
        auto input = blocks(type);
        test_scene::asPairs(input);
        const auto r = run(input, options);
        check(registered(r) == Ids{1,2,3,4,5,6} && r.quality.accepted, "lost an external-pair camera");
        check(r.registrationFailures.empty() && r.quality.rmsPixels < 1e-3, "invalid local pair result");
        const bool joined = type == Bridge::SharedDepth;
        check(r.status == (joined ? Status::Success : Status::PartialSuccess) &&
              r.components.size() == (joined ? 1 : 2), "wrong external-pair merge");
        for (const auto& c : r.cameras)
        {
            const auto& component = r.components.at(joined || c.imageId <= 3 ? 0 : 1);
            check(c.componentId == component.id, "external image mapped to wrong component");
        }
        for (const auto& p : r.points)
            check(p.position.frame == (p.componentId == r.cameras.front().componentId ?
                  r.cameras.front() : r.cameras.back()).pose->frame, "external point frame mismatch");
        if (!joined)
            check(r.cameras.front().pose->frame != r.cameras.back().pose->frame, "external gauges collapsed");
    }
}

void testCascade()
{
    Options options;
    options.poseMode = PoseMode::Unposed;
    options.intrinsicPolicy = IntrinsicPolicy::Fixed;
    options.quality.retryFixedTracks = false;
    options.recoverComponents = true;
    for (auto type : {Bridge::Chain, Bridge::ChainWithPending})
    {
        const auto input = blocks(type);
        const auto result = run(input, options);
        if (!result.succeeded())
            for (const auto& m : result.componentMerges)
                std::cerr << m.targetId << " <- " << m.sourceId << ": " << m.reason << " " << m.inliers << '\n';
        check(result.succeeded() && result.components.size() == 1 &&
              registered(result).size() == input.images.size(), "newly supported merge or view was not reconsidered");
        check(result.quality.rmsPixels < 1e-3 && result.points.size() == input.tracks.size(),
              "cascaded merge lost observations");
        check(std::count_if(result.componentMerges.begin(), result.componentMerges.end(),
              [](const auto& m) { return m.accepted; }) == 2, "unexpected chain of Sim(3) fits");
    }
    const auto degenerate = run(blocks(Bridge::Collinear), options);
    check(degenerate.status == Status::PartialSuccess && degenerate.components.size() == 2 &&
          !degenerate.componentMerges.front().accepted, "near-collinear bridge fixed a false roll");
    bool cancel = false;
    Callbacks callbacks;
    callbacks.onProgress = [&](Stage stage, double) { cancel |= stage == Stage::ComponentMerge; };
    callbacks.shouldCancel = [&] { return cancel; };
    const auto interrupted = run(blocks(Bridge::SharedDepth), options, callbacks);
    check(interrupted.status == Status::Cancelled &&
          std::none_of(interrupted.componentMerges.begin(), interrupted.componentMerges.end(),
              [](const auto& m) { return m.accepted; }), "merge continued after cancellation");
}

void test(Bridge bridge)
{
    auto problem = blocks(bridge);
    Options options;
    options.initializeFromTracks = true;
    options.intrinsicPolicy = IntrinsicPolicy::Fixed;
    options.quality.retryFixedTracks = false;
    options.numericBackend = NumericBackend::Cpu;
    const auto first = run(problem, options);
    std::cout << "before recovery " << registered(first).size() << "/6, " << first.points.size()
              << " points" << std::endl;
    check(first.status == Status::PartialSuccess && registered(first) == Ids{1,2,3}, "unexpected primary block");
    check(first.registrationFailures.size() == 3, "missing per-view failure record");
    const auto& f = first.registrationFailures.front();
    check(f.imageId == 4 && f.stage == RegistrationStage::Correspondences &&
          f.reason == "insufficient_2d_3d" && !f.resectionAttempted, "wrong last failure");
    const bool depth = bridge == Bridge::SharedDepth || bridge == Bridge::Inconsistent;
    check(f.independentCorrespondences == (depth ? 4 : 0) &&
          f.finalSharedTracks == (depth ? 4 : 0), "incorrect usable correspondence count");
    check(!f.neighbors.empty() && f.neighbors.front().imageId != 4, "lost rematching neighbors");
    const auto& work = first.attempts.at(0).work;
    check(work.elapsedSeconds > 0 && work.initialPairs.calls && work.trialBundle.calls &&
          work.structure.calls && work.resections.calls && work.growthBundle.calls &&
          work.localBundle.calls && work.finalBundle.calls, "missing solver work");
    options.recoverComponents = true;
    const auto result = run(problem, options);
    check(registered(result) == Ids{1,2,3,4,5,6}, "second locally supported block was lost");
    check(result.registrationFailures.empty(), "failures leaked across a recovery");
    for (const auto& attempt : result.attempts)
        if (attempt.componentId)
            for (const auto& g : attempt.calibrationGroups)
                check(g.componentId == *attempt.componentId, "calibration assigned to the wrong component");
    check(result.componentMerges.size() == 1, "missing merge evidence");
    const auto& merge = result.componentMerges.front();
    check(merge.sharedTracks == (depth ? 4 : bridge == Bridge::TwoViewOnly ? 12 : 0),
          "missing raw cross-component matches");
    check(merge.reliablePairs == (depth ? 4 : 0), "two-view tracks counted as independent depths");
    check(merge.accepted == (bridge == Bridge::SharedDepth), "wrong merge decision");
    if (bridge == Bridge::SharedDepth)
    {
        check(result.succeeded() && result.components.size() == 1, "consistent anchors not merged");
        check(result.points.size() == 217 && result.quality.rmsPixels < 1e-3, "incorrect merged point membership");
        check(Ids(result.assembledTrackIds.begin(), result.assembledTrackIds.end()).size() ==
              result.assembledTrackIds.size(), "duplicate assembled track IDs after merge");
    }
    else
    {
        check(result.status == Status::PartialSuccess && result.components.size() == 2, "false common gauge");
        check(result.components[0].imageIds == std::vector<EntityId>{1,2,3}, "primary membership changed");
        check(result.components[1].imageIds == std::vector<EntityId>{4,5,6}, "secondary membership changed");
        const auto& left = result.cameras.front();
        const auto& right = result.cameras.back();
        check(left.pose->frame != right.pose->frame &&
              left.pose->frame == left.model->groundFrame() && right.pose->frame == right.model->groundFrame(),
              "split networks published identical frame identifiers");
        for (const auto& point : result.points)
        {
            const auto& owner = point.componentId == left.componentId ? left : right;
            const auto& other = point.componentId == left.componentId ? right : left;
            check(owner.pose->frame == point.position.frame && !other.model->groundToImage(point.position),
                  "a cross-component projection in an unrelated frame was accepted");
        }
    }
}
}

int main()
{
    try
    {
        testSeedFailure();
        testCascade();
        testCrossResection();
        testExternalPairs();
        for (auto bridge : {Bridge::SharedDepth, Bridge::TwoViewOnly, Bridge::None, Bridge::Inconsistent})
            test(bridge);
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
