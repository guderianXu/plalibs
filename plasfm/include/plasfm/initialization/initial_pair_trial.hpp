#pragma once

#include "plasfm/bundle/frame_bundle.hpp"
#include "plasfm/initialization/two_view_initialize.hpp"
#include "plasfm/options.hpp"
#include "plasfm/tracks/track_graph.hpp"

#include <optional>
#include <vector>

namespace plasfm::initialization
{

struct InitialPairTrial
{
    InitialPairCandidate candidate;
    InitialPairScore score;
    TwoViewResult initialization;
    bundle::FrameBundleResult bundle;

    bool succeeded() const noexcept
    {
        return initialization.succeeded() && bundle.succeeded();
    }
};

/** Score two-view BA and, when possible, verify one additional camera by resection.
 * The bundle remains a two-view seed. alignedCameraCount includes the trial view.
 */
InitialPairTrial evaluateInitialPairTrial(const Problem& problem,
                                          const std::vector<TrackInput>& tracks,
                                          const InitialPairCandidate& candidate,
                                          const Options& options = {},
                                          const PairTrialOptions& settings = {});

/** Evaluate all verified pairs in input order and select the exact winner. */
std::optional<InitialPairTrial> selectBestInitialPairTrial(
    const Problem& problem,
    const std::vector<TrackInput>& tracks,
    const Options& options = {},
    const PairTrialOptions& settings = {});

} // namespace plasfm::initialization
