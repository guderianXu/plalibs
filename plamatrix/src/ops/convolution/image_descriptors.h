#pragma once

#include <cmath>
#include "plamatrix/tensor/ops/image_descriptors.h"

#ifdef __CUDACC__
#define PM_DESC_HD __host__ __device__
#else
#define PM_DESC_HD
#endif

namespace plamatrix::internal::descriptors
{
    struct Layers
    {
        const float* data[8]{};
        float gain[8]{};
    };

    Layers checkedLayers(const std::vector<Tensor>& images, const std::vector<float>& gains, std::vector<Tensor>& inputs);

    PM_DESC_HD inline float interiorResponse(const float* p, Index i, Index w, float gain)
    {
        return (4 * p[i] - p[i-1] - p[i+1] - p[i-w] - p[i+w]) * gain;
    }

    PM_DESC_HD inline float response(const float* p, Index i, Index h, Index w, float gain)
    {
        if (i < w || i >= (h - 1) * w || i % w == 0 || i % w == w - 1) return 0;
        return interiorResponse(p, i, w, gain);
    }

    struct Frame
    {
        float x, y, scale, sine, cosine;
        Index border;
    };

    PM_DESC_HD inline Frame prepare(const float* f, Index h, Index w)
    {
        if (!(f[0] >= 0 && f[0] < w && f[1] >= 0 && f[1] < h && f[2] > 0 &&
              f[2] < h && f[2] < w && ::fabsf(f[3]) < INFINITY))
            return {};
        const Index b = Index(f[2] + 0.5f);
        if (2*b >= h || 2*b >= w) return {};
        return {f[0], f[1], f[2]*1.1f, ::sinf(-f[3]), ::cosf(-f[3]), b};
    }

    // Five 7x7 cells followed by two complementary sets of 4x4 cells.
    PM_DESC_HD inline void sample(const float* p, Index h, Index w, const Frame& f, int j, float* values)
    {
        constexpr int cells[]{0,2,4,6,8, 1,3,5,9,12,15,19,21,23, 0,2,4,6,7,8,10,11,13,14,16,17,18,20,22,24};
        const int side = j < 245 ? 7 : 4, grid = j < 245 ? 3 : 5;
        const int cell = cells[j < 245 ? j/49 : 5 + (j-245)/16];
        const int offset = j < 245 ? j%49 : (j-245)%16;
        const float u = side*(cell%grid) - 10 + offset%side;
        const float v = side*(cell/grid) - 10 + offset/side;
        const float c = f.cosine, s = f.sine;
        const Index b = f.border;
        Index x = Index((u*c - v*s)*f.scale + f.x);
        Index y = Index((u*s + v*c)*f.scale + f.y);
        x = x < b ? b : (x >= w-b ? w-1-b : x);
        y = y < b ? b : (y >= h-b ? h-1-b : y);
        const Index i = y*w+x;
        const float dx = p[i+b] - p[i-b], dy = p[i+b*w] - p[i-b*w];
        values[j] = p[i];
        values[645+j] = c*dx + s*dy;
        values[1290+j] = c*dy - s*dx;
    }

    PM_DESC_HD inline float cellSum(const float* values, int k)
    {
        const int cell = k%30;
        const int start = (k/30)*645 + (cell < 5 ? cell*49 : 245+(cell-5)*16);
        float sum = 0;
        for (int j = 0; j < (cell < 5 ? 49 : 16); ++j) sum += values[start+j];
        return sum;
    }

    PM_DESC_HD inline unsigned char pack(const float* sums, int byte)
    {
        unsigned char result = 0;
        for (int j = 0; j < 8; ++j)
        {
            const int bit = byte*8+j;
            if (bit >= 498) break;
            const int n = bit < 30 ? 5 : (bit < 138 ? 9 : 16);
            const int local = bit - (n == 5 ? 0 : (n == 9 ? 30 : 138));
            const int pairs = n*(n-1)/2;
            const int start = (local/pairs)*30 + (n == 5 ? 0 : (n == 9 ? 5 : 14));
            int a = 0, offset = local%pairs;
            while (offset >= n-1-a)
            {
                offset -= n-1-a;
                ++a;
            }
            if (sums[start+a] > sums[start+a+1+offset]) result |= 1u << j;
        }
        return result;
    }

    inline void describeRow(const float* src, Index h, Index w, const float* row, unsigned char* dst)
    {
        const auto f = prepare(row, h, w);
        float values[1935], sums[90];
        for (int j = 0; j < 645; ++j) sample(src, h, w, f, j, values);
        for (int j = 0; j < 90; ++j) sums[j] = cellSum(values, j);
        for (int j = 0; j < 64; ++j) dst[j] = pack(sums, j);
    }

#ifdef PLAMATRIX_WITH_CUDA
    void stackCuda(const Tensor& image, Layers layers, Tensor& out);
    void describeCuda(const Tensor& image, const Tensor& frames, Tensor& out);
#endif
}
#undef PM_DESC_HD
