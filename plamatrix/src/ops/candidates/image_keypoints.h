#pragma once

#include <cmath>
#include "block_extrema.h"
#include "../convolution/image_descriptors.h"
#include "plamatrix/tensor/ops/image_keypoints.h"

#ifdef __CUDACC__
#define PM_POINT_HD __host__ __device__
#else
#define PM_POINT_HD
#endif

namespace plamatrix::internal::candidates
{
    PM_POINT_HD inline void peaks(const float* input, bool* mask, float* angles)
    {
        float temp[36], bins[36];
        float maximum = 0;
        for (int i = 0; i < 36; ++i)
            temp[i] = input[(i+35)%36]*0.25f + input[i]*0.5f + input[(i+1)%36]*0.25f;
        for (int i = 0; i < 36; ++i)
        {
            bins[i] = temp[(i+35)%36]*0.25f + temp[i]*0.5f + temp[(i+1)%36]*0.25f;
            if (bins[i] > maximum) maximum = bins[i];
        }
        int count = 0;
        for (int i = 0; i < 36; ++i)
        {
            const float l = bins[(i+35)%36], r = bins[(i+1)%36], v = bins[i];
            mask[i] = count < 10 && v > 0 && v > l && v > r && v >= maximum*0.8f;
            angles[i] = 0;
            if (!mask[i]) continue;
            ++count;
            float bin = i + (l-r)*0.5f / (l+r-v*2);
            if (bin < 0) bin += 36;
            angles[i] = bin*0.17453292f - 3.1415927410125732f;
        }
    }

    // Encode each 2x2x2 winner as lane + 1 in a nibble, reserving zero for
    // absence. Compact tiles once, preserving maximum-before-minimum order.
    PM_POINT_HD inline std::uint8_t winnerCode(const float* data, TileGrid grid, Index tile,
                                                Index end_y, Index end_x)
    {
        Index xyz[6];
        bool valid[2];
        tileWinners(data, grid, tile, xyz, valid);
        int packed = 0;
        for (int s = 0; s < 2; ++s)
        {
            if (!valid[s] || xyz[3*s + 1] >= end_y || xyz[3*s + 2] >= end_x) continue;
            const int dz = int((xyz[3*s] - 1) & 1);
            const int dy = int((xyz[3*s + 1] - grid.border) & 1);
            const int dx = int((xyz[3*s + 2] - grid.border) & 1);
            packed |= (4 * dz + 2 * dy + dx + 1) << (4 * s);
        }
        return static_cast<std::uint8_t>(packed);
    }

    PM_POINT_HD inline void locate(const float* data, TileGrid grid, Index tile, std::uint8_t* codes, bool* keep)
    {
        const auto code = winnerCode(data, grid, tile, grid.height, grid.width);
        codes[tile] = code;
        keep[tile] = code != 0;
    }

    // The derivative stencil may be a compact 3x3x3 patch. Position and margin
    // checks always use the coordinates of the original image.
    PM_POINT_HD inline bool refine(const float* p, Index w, Index plane, Index address, Index h, Index width,
                                   int octave, float* out)
    {
        const float gx = (p[1]-p[-1])*0.5f, gy = (p[w]-p[-w])*0.5f, gs = (p[plane]-p[-plane])*0.5f;
        const float xx = p[1]+p[-1]-2*p[0], yy = p[w]+p[-w]-2*p[0], ss = p[plane]+p[-plane]-2*p[0];
        const float xy = (p[-w-1]+((p[w+1]-p[w-1])-p[1-w]))*0.25f;
        const float xs = (p[plane+1]-p[plane-1]-p[1-plane]+p[-plane-1])*0.25f;
        const float ys = (p[plane+w]-p[plane-w]-p[w-plane]+p[-plane-w])*0.25f;
        const float spatial = xx*yy-xy*xy, trace = xx+yy;
        if (!(spatial > 0 && trace*trace/spatial < 12.1f)) return false;
        const float a = xy*ys-yy*xs, b = yy*ss-ys*ys, c = xs*ys-ss*xy, d = xy*xs-ys*xx;
        const float determinant = xx*b-(ss*xy-xs*ys)*xy+a*xs;
        if (determinant == 0) return false;
        const float inverse = 1.f/determinant;
        const float ox = -(a*gs+(c*gy+b*gx))*inverse;
        const float oy = -((c*gx+(ss*xx-xs*xs)*gy)+d*gs)*inverse;
        const float os = -(d*gy+a*gx+spatial*gs)*inverse;
        if (!(::fabsf(ox) <= 1 && ::fabsf(oy) <= 1 && ::fabsf(os) <= 1)) return false;
        const float x = (ox+float(address%width))+0.5f, y = (oy+float(address/width%h))+0.5f;
        const float level = float(address/(h * width));
        const float scale = ::expf((level+os)*float(0.6931471805599453/3))*1.6f;
        const float response = p[0]+(gs*os+(gy*oy+gx*ox))*0.5f;
        const float margin = 7*scale;
        if (!(x >= margin && y >= margin && x <= float(width)-margin && y <= float(h)-margin &&
              ::fabsf(response) < INFINITY)) return false;
        out[0] = x;
        out[1] = y;
        out[2] = scale;
        out[3] = 0;
        out[4] = ::fabsf(response)*3;
        out[5] = level;
        out[6] = float(octave);
        out[7] = response < 0 ? -1.f : 1.f;
        out[8] = 0;
        return true;
    }

    PM_POINT_HD inline bool refineWinner(const float* data, TileGrid grid, Index tile, std::uint8_t code,
                                         int sign, int octave, float* out)
    {
        const int lane = ((code >> (4 * sign)) & 15) - 1;
        if (lane < 0) return false;
        const Index x = grid.border + 2 * (tile % grid.cols) + (lane & 1);
        const Index y = grid.border + 2 * ((tile / grid.cols) % grid.rows) + ((lane >> 1) & 1);
        const Index z = 1 + 2 * (tile / grid.cols / grid.rows) + (lane >> 2);
        const Index address = (z * grid.height + y) * grid.width + x;
        return refine(data + address, grid.width, grid.height * grid.width, address, grid.height, grid.width, octave, out);
    }

#ifdef PLAMATRIX_WITH_CUDA
    void locateLaplacianCuda(const Tensor& input, descriptors::Layers layers, TileGrid grid,
                             Tensor& codes, Tensor& flags);
    void refineLaplacianCuda(const Tensor& input, descriptors::Layers layers, TileGrid grid, const Tensor& codes,
                             const Tensor& selected, int octave, Tensor& points, Tensor& flags);
    void peaksCuda(const Tensor& input, Tensor& mask, Tensor& angles);
    void locateCuda(const Tensor& input, TileGrid grid, Tensor& codes, Tensor& flags);
    void refineCuda(const Tensor& input, TileGrid grid, const Tensor& codes, const Tensor& selected, int octave,
                    Tensor& points, Tensor& flags);
#endif
}
#undef PM_POINT_HD
