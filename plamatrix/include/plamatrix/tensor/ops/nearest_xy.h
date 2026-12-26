#pragma once

#include <tuple>

#include "plamatrix/tensor/tensor.h"

namespace plamatrix::v1
{
    /// Exact squared distances and Int64 target indices [Q,k] for Float32 [Q,2] and [T,2].
    /// CPU or CUDA on a common device. Sort by increasing distance, NaNs last, ties by row.
    /// Throws invalid_argument for invalid inputs or k outside [1,min(10,T)], and
    /// overflow_error for more than INT_MAX targets. A query can be its own neighbor.
    PLAMATRIX_API std::tuple<Tensor, Tensor> nearest_xy(const Tensor& queries, const Tensor& targets, Index k);
}
