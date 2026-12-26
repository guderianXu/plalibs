#pragma once

#include "plamatrix/tensor/tensor.h"

namespace plamatrix::v1
{
    /// Select a spatially balanced subset of Float32 CPU/CUDA HCT [N,9] rows.
    /// Returns Int64 indices in input order. Zero limit or N <= limit selects all.
    /// Otherwise ignore malformed/out-of-grid rows and use angle as the last key if oriented.
    /// Throws invalid_argument for invalid shape, device, limit, extent or source scale.
    PLAMATRIX_API Tensor hct_spatial_indices(const Tensor& points, Index limit, Index width, Index height,
                                            float source_scale, bool oriented);
}
