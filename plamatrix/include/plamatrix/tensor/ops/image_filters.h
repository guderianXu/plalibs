#pragma once

#include "plamatrix/tensor/tensor.h"

#define PLAMATRIX_TENSOR_FILTER_CHAIN_API 1

namespace plamatrix::v1
{
    /// Separable X then Y convolution of a CPU/CUDA floating [H,W] image, replicated borders.
    /// Weights are center first, then symmetric pairs in increasing radius (0..32).
    /// Throws invalid_argument for unsupported inputs or nonfinite coefficients.
    PLAMATRIX_API Tensor symmetric_filter2d(const Tensor& image, const std::vector<double>& weights);

    /// Apply each filter to the preceding result, returning all output planes in order.
    /// Same validation and rounding as symmetric_filter2d. Empty weights list returns no planes.
    PLAMATRIX_API std::vector<Tensor> symmetric_filter2d_chain(const Tensor& image,
                                                             const std::vector<std::vector<double>>& weights);

    /// Circular, Gaussian-weighted orientation votes [N,36] from CPU/CUDA floating [H,W] and
    /// [N,3] frames (x,y,scale) of the same dtype/device. Floor centers, positive Y up for gradients.
    /// Sigma = scale * multiplier. Radius is round(3 sigma) capped by max_radius in [0,20].
    /// Invalid frames or incomplete support yield zero rows. Invalid shapes/options throw invalid_argument.
    PLAMATRIX_API Tensor gradient_histogram36(const Tensor& image, const Tensor& frames,
                                             double multiplier, Index max_radius);
}
