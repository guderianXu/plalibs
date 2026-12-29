#pragma once

#include "plamatrix/tensor/ops/hct_guided.h"

#if defined(__CUDACC__)
#define PM_GUIDED_HD __host__ __device__
#else
#define PM_GUIDED_HD
#endif

namespace plamatrix::internal::matching
{
    struct GuidedBest
    {
        int row = -1, first = 513, second = 513;

        PM_GUIDED_HD void consider(int index, int distance)
        {
            if (distance < first)
            {
                second = first;
                first = distance;
                row = index;
            }
            else if (distance < second)
                second = distance;
        }

        PM_GUIDED_HD void write(int* output, float ratio) const
        {
            const bool pass = second <= 512 && float(first) < ratio * float(second);
            output[0] = pass ? row : -1;
            output[1] = pass ? first : 513;
            output[2] = pass ? second : 513;
        }
    };

    PM_GUIDED_HD inline bool validRanges(const int* ranges, int size)
    {
        int last = 0, count = 0;
        for (int k = 0; k < 6; k += 2)
        {
            const int begin = ranges[k], end = ranges[k + 1];
            if (begin < 0 || end < begin || end > size) return false;
            if (begin == end) continue;
            if (begin < last) return false;
            last = end;
            count += end - begin;
        }
        return count >= 256;
    }

    // Each grid cell contributes one set of windows per polarity, independent
    // of the number of descriptors querying it. Caller provides 12 zeroed ints.
    PM_GUIDED_HD inline void guidedWindows(const HctGuidedGrid& grid, const float* sums, int cells,
                                          const int* offsets, int i, int* spans)
    {
        const int cols = grid.source_columns, x = i % cols, y = i / cols;
        int nearest = i;
        if (!(sums[4 * i + 2] > 0))
        {
            nearest = -1;
            int best = 17;
            for (int dy = -4; dy <= 4; ++dy)
            {
                if (y + dy < 0 || y + dy >= cells / cols || dy * dy > best) continue;
                for (int dx = -4; dx <= 4; ++dx)
                {
                    const int d = dx * dx + dy * dy;
                    if (x + dx < 0 || x + dx >= cols || d > 16 || d > best) continue;
                    const int j = (y + dy) * cols + x + dx;
                    if (sums[4 * j + 2] > 0 && (d < best || sums[4 * i + 3] == float(j + 1)))
                    {
                        best = d;
                        nearest = j;
                    }
                }
            }
        }
        float u, v;
        if (nearest >= 0)
        {
            const auto* s = sums + 4 * nearest;
            u = s[0] / s[2];
            v = s[1] / s[2];
        }
        else
        {
            const auto* h = grid.homography;
            const double px = (x + 0.5) * grid.source_step, py = (y + 0.5) * grid.source_step;
            const double w = h[6] * px + h[7] * py + h[8];
            if (w == 0) return;
            u = float((h[0] * px + h[1] * py + h[2]) / w);
            v = float((h[3] * px + h[4] * py + h[5]) / w);
            if (!(u < grid.width && v < grid.height)) return;
        }
        if (!(u >= 0 && v >= 0)) return;
        const int width = grid.target_columns, height = grid.target_rows;
        const float gx = u / float(grid.target_step), gy = v / float(grid.target_step);
        const int cx = gx >= float(width) ? width - 1 : int(gx);
        const int cy = gy >= float(height) ? height - 1 : int(gy);
        int k = 0;
        for (int row = cy ? cy - 1 : 0; row < height && row <= cy + 1; ++row)
        {
            const int start = row * width + (cx ? cx - 1 : 0);
            const int end = row * width + (cx + 2 < width ? cx + 2 : width);
            spans[k] = offsets[start];
            spans[k + 1] = offsets[end];
            spans[k + 6] = offsets[width * height + start];
            spans[k + 7] = offsets[width * height + end];
            k += 2;
        }
    }

#ifdef PLAMATRIX_WITH_CUDA
    void guidedPairCuda(const HctGuidedSide& first, const HctGuidedSide& second, float ratio, Tensor& result);
    void guidedGridCuda(const Tensor& queries, const Tensor& targets, const Tensor& codes, const Tensor& offsets,
                        const Tensor& sums, const HctGuidedGrid& grid, float ratio, Tensor& result);
    void guidedCuda(const Tensor& queries, const Tensor& targets, const Tensor& ranges, float ratio, Tensor& result);
#endif
}
#undef PM_GUIDED_HD
