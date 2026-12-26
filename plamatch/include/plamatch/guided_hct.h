#pragma once

#include "plamatch/hct.h"

namespace plamatch
{
    /// CPU extraction. Scale-ranked seeds and response-ranked detail share a pyramid.
    struct GuidedHctOptions
    {
        std::size_t seedLimit = 2000;
        std::size_t detailLimit = 4000;
        int downscale = 1;
        std::stop_token cancellation;
    };

    struct GuidedHctIndex
    {
        HctIndex seeds;
        HctFeatures detail; ///< Each orientation is a distinct observation in this stream.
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
    /// result indexes detail rows, never the seed keypoints. CPU only.
    GuidedHctResult matchGuidedHct(const GuidedHctIndex& first, const GuidedHctIndex& second,
                                    const MatchOptions& options = {});
} // namespace plamatch
