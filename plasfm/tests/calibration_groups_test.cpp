#include "grouped_scene.hpp"
#include "../src/calibration.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{
using namespace test_scene;

void fixed()
{
    Options options;
    options.initializeFromTracks = true;
    options.intrinsicPolicy = IntrinsicPolicy::Fixed;
    const auto r = run(scene(true, false), options);
    if (!r.succeeded())
        for (const auto& d : r.diagnostics) std::cerr << d.code << " " << d.message << '\n';
    check(r.succeeded() && r.quality.registeredCameras == 6, "grouped raw cameras rejected");
    check(r.calibrationGroups.size() == 2 && r.quality.rmsPixels < 1e-3, "wrong sensor geometry");
    for (const auto& g : r.calibrationGroups)
        check(g.imageIds.size() == 3 && g.initialFocalPixels == g.finalFocalPixels &&
              g.initialFocalPixels == (g.groupId == first ? 1100 : 830), "fixed lens crossed groups");
}
void distortionLimits()
{
    const auto input = scene(false, false);
    Options options;
    options.poseMode = PoseMode::Known;
    options.intrinsicPolicy = IntrinsicPolicy::Fixed;
    auto r = run(input, options);
    check(r.succeeded(), "missing calibration fixture");
    for (auto& c : r.cameras)
    {
        auto state = placamera::FramePinholeNumericState::fromModel(dynamic_cast<const Frame&>(*c.model));
        auto lens = state.calibration();
        lens.k2 = -0.35;
        lens.k3 = 0.35;
        lens.p1 = 0.02;
        state.setCalibration(lens);
        c.model = state.toModel(state.instanceId(), state.definitionId()).value();
    }
    options.intrinsicPolicy = IntrinsicPolicy::Automatic;
    r.effectiveIntrinsicMask[5] = r.effectiveIntrinsicMask[6] = true;
    plasfm::detail::assessCalibration(input, r, options, false);
    for (const auto& g : r.calibrationGroups)
    {
        check(g.atLimitMask == r.effectiveIntrinsicMask && g.confidence == FocalConfidence::Low,
              "unexpected radial limit mask or confidence");
        check(std::find(g.reasons.begin(), g.reasons.end(), "large_radial_distortion") != g.reasons.end(),
              "clipped higher radial terms were not detected");
        check(std::find(g.reasons.begin(), g.reasons.end(), "tangential_limit") == g.reasons.end(),
              "a fixed parameter was counted as a clipped estimate");
    }
    r.effectiveIntrinsicMask = {};
    r.effectiveIntrinsicMask[7] = true;
    plasfm::detail::assessCalibration(input, r, options, false);
    for (const auto& g : r.calibrationGroups)
        check(g.atLimitMask == r.effectiveIntrinsicMask &&
              std::find(g.reasons.begin(), g.reasons.end(), "tangential_limit") != g.reasons.end(),
              "clipped decentering was not detected");
}

void masked(bool unposed, bool pairs)
{
    auto input = scene(unposed, true);
    Options options;
    options.poseMode = unposed ? PoseMode::Unposed : PoseMode::Known;
    options.intrinsicPolicy = IntrinsicPolicy::Mask;
    options.intrinsicGroupMasks[first][0] = true;
    options.intrinsicGroupMasks[second][4] = true;
    if (pairs)
        asPairs(input);
    const auto r = run(input, options);
    if (!r.succeeded())
        for (const auto& d : r.diagnostics) std::cerr << d.code << " " << d.message << '\n';
    check(r.succeeded() && r.calibrationGroups.size() == 2 && r.cameras.size() == 6, "group refinement failed");
    check(r.effectiveIntrinsicMask[0] && r.effectiveIntrinsicMask[4], "missing aggregate mask");
    for (const auto& g : r.calibrationGroups)
    {
        check(g.imageIds.size() == 3 && g.effectiveIntrinsicMask == options.intrinsicGroupMasks.at(g.groupId),
              "wrong group mask");
        std::optional<placamera::FramePinholeNumericState> prior;
        for (const auto& c : r.cameras)
        {
            if (std::find(g.imageIds.begin(), g.imageIds.end(), c.imageId) == g.imageIds.end()) continue;
            auto state = placamera::FramePinholeNumericState::fromModel(dynamic_cast<const Frame&>(*c.model));
            check(state.calibration() == g.finalCalibration && c.effectiveIntrinsicMask == g.effectiveIntrinsicMask,
                  "reported group calibration does not represent the published camera");
            if (prior) check(state.calibration() == prior->calibration(), "group is not shared");
            prior = state;
            const auto& k = state.intrinsics();
            if (g.groupId == first)
            {
                check(k.principalX == 960 && state.distortion().radialK1 == 0, "first group lock violated");
                check(std::abs(k.focalX - 1100) < 5.0, "first group focal not improved");
            }
            else
            {
                check(k.focalX == 830 && k.focalY == 830 && k.principalX == 925, "second group focal moved");
                check(state.distortion().radialK1 < -1e-5, "second group distortion not optimized");
            }
        }
    }
    options.intrinsicGroupMasks[666][0] = true;
    check(run(input, options).status == Status::InvalidInput, "unknown sensor accepted");
    options.intrinsicGroupMasks.erase(666);
    options.intrinsicGroupMasks[second][2] = true;
    check(run(input, options).status == Status::InvalidInput, "unsupported group mask accepted");
}
} // namespace

int main()
{
    try
    {
        fixed();
        distortionLimits();
        masked(false, false);
        masked(true, false);
        masked(true, true);
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
