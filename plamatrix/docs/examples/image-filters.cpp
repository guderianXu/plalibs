#include <plamatrix/tensor.h>
#include <plamatrix/tensor/ops/distance.h>
#include <plamatrix/tensor/ops/hct_guided.h>
#include <plamatrix/tensor/ops/hct_matching.h>
#include <plamatrix/tensor/ops/hct_pyramid.h>
#include <plamatrix/tensor/ops/hct_selection.h>
#include <plamatrix/tensor/ops/image_keypoints.h>
#include <plamatrix/tensor/ops/image_descriptors.h>
#include <plamatrix/tensor/ops/image_filters.h>
#include <plamatrix/tensor/ops/nearest_xy.h>

int main()
{
    namespace pm = plamatrix;
    const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
    auto image = pm::full({17, 17}, 1, options);
    const std::vector<std::vector<double>> filters(5, {0.5, 0.25});
    auto octave = pm::symmetric_filter2d_chain(image, filters);
    auto smooth = octave.front();
    auto detected = pm::hct_laplacian_extrema(octave, {1, 2, 3, 4, 5}, 0);
    float frame[]{8, 8, 1};
    auto frames = pm::from_blob(frame, {1, 3}, options);
    auto votes = pm::gradient_histogram36(smooth, frames, 1.5, 20);
    auto responses = pm::laplacian_stack({image, smooth}, {1, 2});
    float oriented[]{8, 8, 1, 0};
    auto descriptor = pm::mldb498(smooth, pm::from_blob(oriented, {1, 4}, options));
    auto peaks = pm::orientation_peaks36(votes);
    auto points = pm::hct_extrema(pm::zeros({5, 32, 32}, options), 0);
    float rows[]{8, 8, 1, 0, 2, 1, 0, 1, 0, 7, 7, 1, 0, 1, 2, 0, 1, 0};
    auto candidates = pm::from_blob(rows, {2, 9}, options);
    auto indices = pm::hct_spatial_indices(candidates, 1, 17, 17, 1.f, false);
    auto selected = candidates.index_select(0, indices);
    const std::vector<pm::Tensor> planes{image, smooth, smooth};
    auto histograms = pm::hct_pyramid_histogram36(planes, selected);
    auto descriptors = pm::hct_pyramid_mldb498(planes, selected);
    auto xy = candidates.narrow(1, 0, 2);
    auto [distances, neighbors] = pm::nearest_xy(xy, xy, 2);
    auto keep = pm::hct_local_mask(distances, neighbors, distances, neighbors, 1, 1);

    std::uint8_t bytes[]{0, 255};
    auto binary = pm::from_blob(bytes, {2, 1}, options.dtype(pm::kUInt8));
    auto order = pm::arange(2, options.dtype(pm::kInt64));
    pm::TensorStream stream(binary.device());
    auto result = stream.nearest2(binary, binary, pm::DistanceMetric::Hamming, true).wait();
    pm::HctMatchGroup group{order, order, result[0], result[1], result[2], result[3]};
    auto matches = pm::hct_match_candidates(order, order, order, order, {group}, 0.8f);
    auto mixed = pm::hct_guided_spatial_indices(candidates, 1, 1, 17, 17, 1.f, false);
    auto query = pm::zeros({1, 64}, options.dtype(pm::kUInt8));
    auto targets = pm::full({256, 64}, 255, options.dtype(pm::kUInt8));
    targets.narrow(0, 17, 1).copy_(query);
    int spans[]{0, 128, 128, 256, 0, 0};
    auto ranges = pm::from_blob(spans, {1, 6}, options.dtype(pm::kInt32));
    auto hit = pm::hct_guided_search(query, targets, ranges, 0.8f);
    int codes[]{0}, offsets[]{0, 256, 256};
    float sums[]{8.f, 8.f, 1.f, 0.f};
    auto grid_hit = pm::hct_guided_grid_search(
        query, targets, pm::from_blob(codes, {1}, options.dtype(pm::kInt32)),
        pm::from_blob(offsets, {3}, options.dtype(pm::kInt32)), pm::from_blob(sums, {1, 4}, options),
        pm::HctGuidedGrid{1, 17, 1, 1, 17, 17, 17}, 0.8f);
    return grid_hit.data_ptr<int>()[0] == 17 && detected.numel() == 0 && keep.nonzero().numel() == 0 &&
           mixed.numel() == 2 && hit.data_ptr<int>()[0] == 17 &&
           matches.directional_count == 4 && matches.pairs.size(0) == 2 &&
           peaks.first.nonzero().numel() == 0 && points.numel() == 0 &&
           distances.data_ptr<float>()[1] == 2.f && neighbors.data_ptr<pm::Index>()[1] == 1 &&
           indices.numel() == 1 && histograms.numel() == 36 && descriptors.numel() == 64 &&
           responses.size(0) == 2 && descriptor.numel() == 64 ? 0 : 1;
}
