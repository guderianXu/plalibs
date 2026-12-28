#pragma once

#include "plamatch/features.h"
#include "plamatch/image.h"

namespace plamatch
{
    using SiftDescriptor = std::array<float, 128>;

    struct SiftFeatures
    {
        std::size_t width = 0;
        std::size_t height = 0;
        bool rootSift = false;
        std::vector<Keypoint> keypoints;
        std::vector<SiftDescriptor> descriptors;
        /// Actual device for scale space, refinement, orientation, descriptor and selection.
        std::string execution = "cpu";
        void validate() const;
    };

    struct SiftOptions
    {
        std::size_t maxKeypoints = 4000;
        int maxOctaves = 6;
        int intervals = 3;
        double sigma = 1.6;
        double contrastThreshold = 0.04;
        double edgeThreshold = 10.0;
        bool rootSift = false;
        ExecutionOptions execution;
    };

    SiftFeatures
    extractSift(const GrayImage& image, const SiftOptions& options = {}, const GrayImage* valid_mask = nullptr);
    /// Limit idle CPU SIFT/RootSIFT workspace bytes and return the previous limit. Zero disables reuse.
    std::size_t setSiftWorkspaceCacheLimit(std::size_t bytes);
    /// Release idle SIFT workspaces and return the freed payload bytes. Live extractions are unaffected.
    std::size_t clearSiftWorkspaceCache();

    MatchResult matchSift(const SiftFeatures& first, const SiftFeatures& second, const MatchOptions& options = {});
} // namespace plamatch
