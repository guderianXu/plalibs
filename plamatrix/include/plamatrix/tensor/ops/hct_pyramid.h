#pragma once

#include "plamatrix/tensor/tensor.h"

namespace plamatrix::v1
{
    /// CPU/CUDA Float32 [N,9] HCT points and 1..6 octaves of three Float32 planes each.
    /// Plane index = 3 * octave + level - 1 (columns 6 and 5). Returns [N,36] votes
    /// in point order, with sigma = 1.5 * scale and a maximum radius of 20.
    /// Missing levels yield zero rows. Invalid shapes, dtype or device throw invalid_argument.
    PLAMATRIX_API Tensor hct_pyramid_histogram36(const std::vector<Tensor>& planes, const Tensor& points);

    /// Same layout and validation as hct_pyramid_histogram36. Returns UInt8 [N,64] MLDB
    /// in point order, using the orientation in column 3. Missing levels yield zero rows.
    PLAMATRIX_API Tensor hct_pyramid_mldb498(const std::vector<Tensor>& planes, const Tensor& points);
}
