#pragma once

#include "plamatrix/tensor/ops/nearest_xy.h"

#ifdef __CUDACC__
#define PM_XY_HD __host__ __device__
#else
#define PM_XY_HD
#endif

namespace plamatrix::internal::distance
{
    constexpr int XY_CAPACITY = 10;

    PM_XY_HD inline bool closer(float a, float b)
    {
        return a < b || (b != b && a == a);
    }

    PM_XY_HD inline void nearestRow(const float* query, const float* targets, int count, int k,
                                    float* distances, Index* indices)
    {
        float best[XY_CAPACITY]{};
        int ids[XY_CAPACITY];
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (int j = 0; j < XY_CAPACITY; ++j) ids[j] = -1;
        const float x = query[0], y = query[1];
        // Visiting targets in row order makes an exact tie a no-op. Keep the short
        // list in registers and skip candidates that cannot improve its last entry.
        for (int i = 0; i < count; ++i)
        {
            const auto* other = targets + 2 * Index(i);
            const float dx = x - other[0], dy = y - other[1];
#ifdef __CUDA_ARCH__
            const float d = __fadd_rn(__fmul_rn(dx, dx), __fmul_rn(dy, dy));
#else
            // Match two Float32 multiplies and one add, including on FMA-capable CPUs.
            const volatile float xx = dx * dx, yy = dy * dy;
            const float d = xx + yy;
#endif
            if (ids[XY_CAPACITY - 1] >= 0 && !closer(d, best[XY_CAPACITY - 1])) continue;
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
            for (int j = XY_CAPACITY - 1; j >= 0; --j)
            {
                if (ids[j] >= 0 && !closer(d, best[j])) break;
                if (j < XY_CAPACITY - 1)
                {
                    best[j + 1] = best[j];
                    ids[j + 1] = ids[j];
                }
                best[j] = d;
                ids[j] = i;
            }
        }
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
        for (int j = 0; j < XY_CAPACITY; ++j)
        {
            if (j >= k) break;
            distances[j] = best[j];
            indices[j] = ids[j];
        }
    }

#ifdef PLAMATRIX_WITH_CUDA
    void nearestXYCuda(const Tensor& queries, const Tensor& targets, int k, Tensor& distances, Tensor& indices);
#endif
}

#undef PM_XY_HD
