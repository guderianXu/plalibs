#pragma once

#include <memory>
#include <mutex>
#include <utility>

#include "tensor_backend.h"
#include "plamatch/hct.h"
#include "plamatch/sift.h"

namespace plamatch::tensor_detail
{
    enum Column
    {
        X,
        Y,
        Scale,
        Angle,
        Response,
        Level,
        Octave,
        Polarity,
        Bin,
        Columns
    };
    struct DeviceFeatures
    {
        pm::Tensor points;   // [N, Columns], local octave geometry, Float32.
        pm::Tensor detector; // [N], Int64 identity before orientation expansion.
        pm::Tensor descriptor;
    };
    struct MatchInput
    {
        pm::Tensor descriptor, xy, detector, source, polarity;
        // A nonnegative split replaces the polarity tensor for ordered HCT rows [-1..., +1...].
        pm::Index polaritySplit = -1;
    };
    MatchInput uploadMatch(const HctFeatures& features, pm::Device device);
    MatchInput uploadMatch(const SiftFeatures& features, pm::Device device);
    std::vector<Match> exportMatches(const pm::Tensor& pairs, const pm::Tensor& distances);
    pm::Tensor upperMedianDistance(const pm::Tensor& values, const ExecutionOptions& execution);
    pm::Tensor localFilter(const pm::Tensor& first_xy,
                           const pm::Tensor& second_xy,
                           std::size_t first_extent,
                           std::size_t second_extent,
                           const ExecutionOptions& execution);
    pm::Tensor indices(pm::Index count, const pm::Tensor& like);
    pm::Tensor compact(const pm::Tensor& mask);
    pm::Tensor roundAway(const pm::Tensor& values);
    pm::Tensor prefixSum(const pm::Tensor& values);
    pm::Tensor prefixMax(const pm::Tensor& values);
    pm::Tensor stableOrder(const std::vector<pm::Tensor>& keys, const ExecutionOptions& execution);
    pm::Tensor canonicalSources(const pm::Tensor& detector, const ExecutionOptions& execution);
    pm::Tensor column(const pm::Tensor& points, Column which);
    pm::Tensor sourceFactor(const pm::Tensor& points, float source_scale = 1.0F);
    DeviceFeatures take(const DeviceFeatures& features, const pm::Tensor& rows);
    pm::Tensor describeGroups(const std::vector<std::vector<pm::Tensor>>& pyramid,
                              const pm::Tensor& points,
                              bool hct,
                              const SiftOptions& sift_options,
                              const ExecutionOptions& execution);
    void exportFeatures(const DeviceFeatures& features,
                        std::vector<Keypoint>& keypoints,
                        std::vector<BinaryDescriptor>* hct,
                        std::vector<SiftDescriptor>* sift,
                        float source_scale,
                        const ExecutionOptions& execution);
    pm::Tensor sample(const pm::Tensor& image, const pm::Tensor& x, const pm::Tensor& y);
    std::pair<pm::Tensor, pm::Tensor> sampleGradient(const pm::Tensor& image, const pm::Tensor& x, const pm::Tensor& y);
    pm::Tensor sampleBilinear(const pm::Tensor& image, const pm::Tensor& x, const pm::Tensor& y);
    pm::Tensor seedSift(const pm::Tensor& volume, int intervals, double threshold);
    pm::Tensor seedHct(const pm::Tensor& volume, const ExecutionOptions& execution);
    pm::Tensor refineHct(const pm::Tensor& volume, const pm::Tensor& seeds, int octave);
#if __has_include(<plamatrix/tensor/ops/hct_pyramid.h>) && __has_include(<plamatrix/tensor/ops/image_keypoints.h>) && \
    __has_include(<plamatrix/tensor/ops/image_filters.h>)
    DeviceFeatures orientHctPyramid(const std::vector<pm::Tensor>& planes, const DeviceFeatures& candidates,
                                    const ExecutionOptions& execution);
#endif
    pm::Tensor refineSift(const pm::Tensor& volume, const pm::Tensor& seeds, int octave, const SiftOptions& options);
    DeviceFeatures orient(const pm::Tensor& image,
                          const DeviceFeatures& candidates,
                          bool hct,
                          const ExecutionOptions& execution,
                          int support_radius = 20);
    pm::Tensor describeHct(const pm::Tensor& image, const pm::Tensor& points, const ExecutionOptions& execution);
    pm::Tensor describeSift(
        const pm::Tensor& image, const pm::Tensor& points, int radius, bool root, const ExecutionOptions& execution);
    pm::Tensor selectSpatial(const pm::Tensor& points,
                             std::size_t limit,
                             std::size_t width,
                             std::size_t height,
                             float source_scale,
                             bool oriented,
                             const ExecutionOptions& execution);
    // A positive extra scale quota enables Guided HCT's joint selection at both stages.
    HctFeatures extractHct(const GrayImage& image, const HctOptions& options, const GrayImage* mask,
                           std::size_t scaleQuota = 0, pm::Tensor* retained = nullptr);
    HctFeatures extractHctResident(const pm::Tensor& image, const HctOptions& options, const pm::Tensor& mask,
                                   std::size_t scaleQuota = 0, pm::Tensor* retained = nullptr);
    SiftFeatures extractSift(const GrayImage& image, const SiftOptions& options, const GrayImage* mask);
    SiftFeatures extractSiftResident(const pm::Tensor& image, const SiftOptions& options, const pm::Tensor& mask);
    struct HctDeviceInput
    {
        pm::Tensor xy, detector, source, popcounts;
        std::array<pm::Tensor, 2> rows, descriptors;
    };
    struct HctDeviceCache
    {
        std::mutex mutex;
        std::shared_ptr<const HctDeviceInput> input;
        std::size_t uploads = 0;
    };
    MatchResult matchHct(const HctFeatures& first, const HctFeatures& second, const MatchOptions& options,
                         HctDeviceCache& firstCache, HctDeviceCache& secondCache);
    MatchResult matchSift(const SiftFeatures& first, const SiftFeatures& second, const MatchOptions& options);
} // namespace plamatch::tensor_detail
