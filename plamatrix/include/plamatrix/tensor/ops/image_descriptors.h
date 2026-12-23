#pragma once

#include "plamatrix/tensor/tensor.h"

namespace plamatrix::v1
{
    /// Float32 CPU/CUDA images [H,W] on one device, 1..8 layers with finite gains.
    /// Returns [L,H,W] with zero borders and gain * (4C-L-R-U-D) inside.
    /// Throws invalid_argument on incompatible layers or gains.
    PLAMATRIX_API Tensor laplacian_stack(const std::vector<Tensor>& images, const std::vector<float>& gains);

    /// Float32 CPU/CUDA image [H,W] and same-device frames [N,4] (x,y,scale,angle in radians).
    /// Returns UInt8 [N,64], 498 low-bit-first MLDB comparisons plus zero padding.
    /// Invalid frames produce zero rows. Incompatible shapes or types throw invalid_argument.
    PLAMATRIX_API Tensor mldb498(const Tensor& image, const Tensor& frames);
}
