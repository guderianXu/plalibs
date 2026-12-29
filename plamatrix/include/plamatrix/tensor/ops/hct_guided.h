#pragma once

#include "plamatrix/tensor/tensor.h"

#define PLAMATRIX_TENSOR_HCT_GRID_API 1

namespace plamatrix::v1
{
    /// Same [N,9] CPU/CUDA input and cell balancing as hct_spatial_indices.
    /// In each cell take floor(quota * response_limit / total) by response,
    /// then fill the remaining slots by scale without reusing rows.
    /// Both limits must be positive. Returns input-ordered Int64 row IDs.
    PLAMATRIX_API Tensor hct_guided_spatial_indices(const Tensor& points, Index response_limit, Index scale_limit,
                                                   Index width, Index height, float source_scale, bool oriented);

    /// Row-major source and target grids. The optional source-to-target
    /// homography uses pixel coordinates relative to the top-left corner.
    /// An all-zero matrix disables projection outside seed support.
    struct HctGuidedGrid
    {
        int source_columns, source_step;
        int target_columns, target_rows, target_step;
        float width, height;
        double homography[9]{};
    };

    /// Predict target cells and search packed descriptors on CPU or CUDA.
    /// Float32 [C,4] stores sums of target x/y, count and optional one-based
    /// preferred source cell for nearest ties within radius four (zero = first).
    /// Int32 [N] codes are 2*source_cell + polarity, and Int32 [2*T+1]
    /// offsets delimit the negative then positive row-major target buckets.
    /// Same descriptor, ratio, output and error conventions as hct_guided_search.
    /// Invalid grid dimensions throw invalid_argument. Unknown codes yield no hit.
    PLAMATRIX_API Tensor hct_guided_grid_search(const Tensor& queries, const Tensor& targets, const Tensor& codes,
                                               const Tensor& offsets, const Tensor& sums, const HctGuidedGrid& grid,
                                               float ratio);

    /// A packed image and its outgoing prediction. Offsets index this image
    /// when it is the target. Sums and grid predict positions in the other image.
    struct HctGuidedSide
    {
        Tensor descriptors, codes, offsets, sums;
        HctGuidedGrid grid;
    };

    /// Equivalent to both directions of hct_guided_grid_search, with the same
    /// validation. Returns Int32 [N+M,3], forward rows first. CUDA shares one
    /// window workspace and synchronizes after submitting both directions.
    PLAMATRIX_API Tensor hct_guided_grid_pair(const HctGuidedSide& first, const HctGuidedSide& second, float ratio);

    /// Local Hamming search on CPU/CUDA UInt8 [N,64] queries and [M,64] packed targets.
    /// Each Int32 [N,6] row gives three ordered, disjoint half-open target ranges.
    /// Empty ranges are ignored. Returns Int32 [N,3] rows (target, best, second).
    /// Malformed ranges, fewer than 256 candidates or a failed strict ratio test
    /// produce (-1,513,513). Invalid shapes, types, devices or ratio throw
    /// invalid_argument. M greater than INT_MAX throws overflow_error.
    PLAMATRIX_API Tensor hct_guided_search(const Tensor& queries, const Tensor& targets, const Tensor& ranges,
                                          float ratio);
}
