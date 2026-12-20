#pragma once

#include <plamatrix/tensor.h>

#include "plamatch/hct.h"
#include "plamatch/sift.h"

namespace plamatch
{
    /// Synchronous extraction from a completed [height,width] Float32 CPU or CUDA Tensor.
    /// Image and optional mask must be finite in [0,1], with matching dimensions and device.
    /// PlaMatrixAuto uses the input device. Cpu and PlaMatrixGpu reject a conflicting input.
    /// No host image copy. Strided inputs may be packed on their own device. Keep aliases
    /// unchanged until return. Keypoints and descriptors are returned on the host.
    HctFeatures extractHctTensor(const plamatrix::Tensor& image, const HctOptions& options,
                                 const plamatrix::Tensor* valid_mask = nullptr);

    /// Same device, layout, mask, ownership and completion rules as extractHctTensor.
    SiftFeatures extractSiftTensor(const plamatrix::Tensor& image, const SiftOptions& options,
                                   const plamatrix::Tensor* valid_mask = nullptr);
} // namespace plamatch
