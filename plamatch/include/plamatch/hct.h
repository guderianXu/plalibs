#pragma once

#include <memory>

#include "plamatch/features.h"
#include "plamatch/image.h"

namespace plamatch
{
    namespace hct_detail { struct GuidedAccess; }
    using BinaryDescriptor = std::array<std::uint8_t, 64>;

    struct HctFeatures
    {
        std::size_t width = 0;
        std::size_t height = 0;
        std::vector<Keypoint> keypoints;
        std::vector<BinaryDescriptor> descriptors;
        /// Actual device for scale space, refinement, orientation, MLDB and selection.
        std::string execution = "cpu";
        void validate() const;
    };

    struct HctOptions
    {
        std::size_t maxKeypoints = 40000;
        int downscale = 1; ///< 0: highest (2W-1); otherwise 1,2,4,8.
        ExecutionOptions execution;
        /// Minimum refined Keypoint::response (3 * absolute normalized LoG). Zero disables filtering.
        float contrastThreshold = 0.0F;
    };

    HctFeatures
    extractHct(const GrayImage& image, const HctOptions& options = {}, const GrayImage* valid_mask = nullptr);

    /// Set the process-wide byte limit for idle CPU pyramid workspaces. Zero disables reuse.
    /// Returns the previous limit. In-flight extractions keep their storage.
    std::size_t setHctWorkspaceCacheLimit(std::size_t bytes);
    /// Drop idle CPU pyramid workspaces and return their total allocated payload in bytes.
    std::size_t clearHctWorkspaceCache();

    BinaryDescriptor computeMldb(const GrayImage& image, float x, float y, float scale, float orientation);
    std::uint32_t hammingDistance(const BinaryDescriptor& first, const BinaryDescriptor& second);

    /// Owns immutable descriptors; CPU 8-tree indices build lazily, safely for concurrent const matching.
    class HctIndex
    {
    public:
        explicit HctIndex(HctFeatures features, std::uint32_t seed = 0x4D455441U);
        ~HctIndex();
        HctIndex(HctIndex&&) noexcept;
        HctIndex& operator=(HctIndex&&) noexcept;
        HctIndex(const HctIndex&) = delete;
        HctIndex& operator=(const HctIndex&) = delete;
        const HctFeatures& features() const;
        /// Release cached Tensor inputs. In-flight matches retain their own reference.
        void clearDeviceCache() const;
        /// Successful device preparations over this index's lifetime, including reloads.
        std::size_t deviceUploadCount() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> _impl;
        friend class GuidedHctBuilder;
        friend struct hct_detail::GuidedAccess;
        friend MatchResult matchHct(const HctIndex&, const HctIndex&, const MatchOptions&);
    };

    MatchResult matchHct(const HctIndex& first, const HctIndex& second, const MatchOptions& options = {});
} // namespace plamatch
