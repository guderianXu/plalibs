#pragma once

#include "plamatch/hct.h"

namespace plamatch
{
    /// Scale-ranked seeds and response-ranked detail share one pyramid.
    struct GuidedHctOptions
    {
        std::size_t seedLimit = 2000;
        std::size_t detailLimit = 4000;
        int downscale = 1;
        std::stop_token cancellation;
        /// Selects extraction only. Use MatchOptions::execution for matching.
        Execution execution = Execution::Cpu;
        /// Preload CUDA seed and detail caches from extraction. False defers each until first use.
        bool preloadDeviceDetail = true;
    };

    struct GuidedHctIndex
    {
        HctIndex seeds;
        HctFeatures detail; ///< Each orientation is a distinct observation in this stream.
        /// Frees both seed and detail caches. In-flight readers keep their snapshots.
        void clearDeviceCache() const;
        /// Number of completed detail preparations, including reloads and preloads.
        std::size_t detailDeviceBuildCount() const;
    };

    /// Build in image order, using one deterministic sequence of forest centres per batch.
    /// Use a separate builder per scene. Finished indices support concurrent const matches.
    class GuidedHctBuilder
    {
    public:
        GuidedHctBuilder();
        ~GuidedHctBuilder();
        GuidedHctBuilder(const GuidedHctBuilder&) = delete;
        GuidedHctBuilder& operator=(const GuidedHctBuilder&) = delete;
        GuidedHctIndex extract(const GrayImage& image, const GuidedHctOptions& options = {});

    private:
        struct State;
        std::unique_ptr<State> state_;
    };

    struct GuidedHctResult
    {
        MatchResult seeds;
        MatchResult expanded;
    };

    /// HCT seed matches predict a local search in both directions. The expanded
    /// result indexes detail rows, never the seed keypoints. PlaMatrixGpu
    /// requires CUDA. CUDA predicts the search windows. The CPU resolves ties and fits any homography.
    GuidedHctResult matchGuidedHct(const GuidedHctIndex& first, const GuidedHctIndex& second,
                                    const MatchOptions& options = {});

    /// Zero-based image pairs. Results follow the input order, including repeated and reversed pairs.
    /// CUDA overlaps seed aggregation and fitting with device work for up to maxInFlight pairs (1..16).
    /// Inputs must remain unchanged throughout the call. Use chunks to bound result storage.
    std::vector<GuidedHctResult> matchGuidedHctBatch(std::span<const GuidedHctIndex> images,
        std::span<const std::array<std::size_t, 2>> pairs, const MatchOptions& options = {},
        std::size_t maxInFlight = 6);
} // namespace plamatch
