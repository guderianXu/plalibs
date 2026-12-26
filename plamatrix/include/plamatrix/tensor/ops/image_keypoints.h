#pragma once

#include <utility>
#include <vector>
#include "plamatrix/tensor/tensor.h"

#define PLAMATRIX_TENSOR_HCT_LAPLACIAN_API 1

namespace plamatrix::v1
{
    /// Float32 CPU/CUDA [N,36] histograms. Returns a Bool peak mask and Float32
    /// angles in radians, both [N,36]. Non-peak angles are zero. Invalid input throws invalid_argument.
    PLAMATRIX_API std::pair<Tensor, Tensor> orientation_peaks36(const Tensor& histogram);

    /// Detect and refine HCT extrema in a CPU/CUDA Float32 [5,H,W] response volume.
    /// Returns [N,9] rows (x,y,scale,angle,response,level,octave,polarity,bin).
    /// Angle and bin start at zero. Invalid inputs throw invalid_argument.
    PLAMATRIX_API Tensor hct_extrema(const Tensor& volume, int octave);

    /// Equivalent to hct_extrema(laplacian_stack(images, gains), octave). CUDA
    /// evaluates responses in tiles. Requires five matching Float32 CPU/CUDA
    /// planes, five finite gains and a nonnegative octave, otherwise invalid_argument.
    PLAMATRIX_API Tensor hct_laplacian_extrema(const std::vector<Tensor>& images,
                                              const std::vector<float>& gains, int octave);
}
