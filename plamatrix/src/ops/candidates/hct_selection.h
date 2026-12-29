#pragma once

#include <cfloat>
#include <cmath>

#include "plamatrix/tensor/ops/hct_selection.h"

#ifdef __CUDACC__
#define PM_SELECT_HD __host__ __device__
#else
#define PM_SELECT_HD
#endif

namespace plamatrix::internal::candidates
{
    struct SpatialGrid
    {
        int side;
        float width, height, source_scale;

        PM_SELECT_HD int cells() const { return side * side; }

        PM_SELECT_HD float factor(const float* p) const
        {
            return float(1U << int(p[6])) * source_scale;
        }

        PM_SELECT_HD int cell(const float* p) const
        {
            // Keep the original Float32 operations and truncation toward zero.
            if (!(p[6] >= 0 && p[6] < 6 && p[6] == int(p[6]))) return cells();
            const float scale = factor(p);
            const float x = ((p[0] - 0.5f) * scale + 0.5f) * side / width;
            const float y = ((p[1] - 0.5f) * scale + 0.5f) * side / height;
            if (!(x > -1 && x < side && y > -1 && y < side)) return cells();
            for (int k = 2; k <= 7; ++k)
                if (!(::fabsf(p[k]) <= FLT_MAX)) return cells();
            return int(y) * side + int(x);
        }
    };

    struct SpatialLess
    {
        const float* points;
        const int* cells;
        SpatialGrid grid;
        bool oriented;
        // In the second pass, retain the response winners at the front of
        // each cell. Rank all other rows by scale, then by response.
        const bool* winners = nullptr;

        PM_SELECT_HD bool operator()(int a, int b) const
        {
            if (cells[a] != cells[b]) return cells[a] < cells[b];
            if (cells[a] == grid.cells()) return a < b;
            const auto* x = points + Index(a) * 9;
            const auto* y = points + Index(b) * 9;
            if (winners && winners[a] != winners[b]) return winners[a];
            if (!winners && x[4] != y[4]) return x[4] > y[4];
            const float sx = x[2] * grid.factor(x), sy = y[2] * grid.factor(y);
            if (sx != sy) return sx > sy;
            if (winners && x[4] != y[4]) return x[4] > y[4];
            if ((x[7] > 0) != (y[7] > 0)) return x[7] > 0;
            if (x[6] != y[6]) return x[6] > y[6];
            if (x[5] != y[5]) return x[5] > y[5];
            if (x[1] != y[1]) return x[1] > y[1];
            if (x[0] != y[0]) return x[0] > y[0];
            if (oriented && x[3] != y[3]) return x[3] > y[3];
            return a < b;
        }
    };

#ifdef PLAMATRIX_WITH_CUDA
    void selectSpatialCuda(const Tensor& points, SpatialGrid grid, int limit, bool oriented,
                           float response_fraction, Tensor& keep);
#endif
}
#undef PM_SELECT_HD
