#include <plamatrix/tensor.h>
#include <plamatrix/tensor/ops/image_keypoints.h>
#include <plamatrix/tensor/ops/image_descriptors.h>
#include <plamatrix/tensor/ops/image_filters.h>

int main()
{
    namespace pm = plamatrix;
    const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
    auto image = pm::full({17, 17}, 1, options);
    auto smooth = pm::symmetric_filter2d(image, {0.5, 0.25});
    float frame[]{8, 8, 1};
    auto frames = pm::from_blob(frame, {1, 3}, options);
    auto votes = pm::gradient_histogram36(smooth, frames, 1.5, 20);
    auto responses = pm::laplacian_stack({image, smooth}, {1, 2});
    float oriented[]{8, 8, 1, 0};
    auto descriptor = pm::mldb498(smooth, pm::from_blob(oriented, {1, 4}, options));
    auto peaks = pm::orientation_peaks36(votes);
    auto points = pm::hct_extrema(pm::zeros({5, 32, 32}, options), 0);
    return peaks.first.nonzero().numel() == 0 && points.numel() == 0 &&
           responses.size(0) == 2 && descriptor.numel() == 64 ? 0 : 1;
}
