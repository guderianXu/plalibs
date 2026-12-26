#pragma once

#include <vector>

#include "plamatrix/tensor/tensor.h"

namespace plamatrix::v1
{
    /// One polarity. Int64 row maps [A], [B] and both pairs of [A,2], [B,2]
    /// Hamming outputs from TensorStream::nearest2(..., true). A and B must be >= 2.
    struct HctMatchGroup
    {
        Tensor first_rows, second_rows;
        Tensor forward_distances, forward_indices, reverse_distances, reverse_indices;
    };

    struct HctMatches
    {
        Tensor pairs;   ///< Int64 [M,4], both source rows followed by the winning descriptor rows.
        Tensor quality; ///< Float32 [M,2], best distance and best/second in the winning direction.
        Index directional_count = 0; ///< Unique targets after strict ratio filtering, before detector deduplication.
    };

    /// Filter up to two groups on a common CPU/CUDA device. Int64 detector/source
    /// vectors describe the full descriptor sets. Break equal-distance ties by group,
    /// then forward before reverse, then query row. Return rows in source-pair order.
    /// Invalid shapes, indices, distances or ratio outside (0,1) throw invalid_argument.
    /// More than INT_MAX combined query rows throws overflow_error.
    PLAMATRIX_API HctMatches hct_match_candidates(const Tensor& first_detector, const Tensor& first_source,
                                                 const Tensor& second_detector, const Tensor& second_source,
                                                 const std::vector<HctMatchGroup>& groups, float ratio);

    /// Compare two nearest_xy self-neighborhoods (Float32 squared distances and Int64
    /// indices [N,min(10,N)]). Require three common accepted neighbors. The first
    /// five use four times the upper median fifth distance, the rest use the supplied
    /// squared radii. Returns Bool [N], all false for N <= 7. Invalid shapes, types,
    /// devices or negative/NaN thresholds throw invalid_argument.
    PLAMATRIX_API Tensor hct_local_mask(const Tensor& first_distances, const Tensor& first_indices,
                                       const Tensor& second_distances, const Tensor& second_indices,
                                       float first_radius_squared, float second_radius_squared);
}
