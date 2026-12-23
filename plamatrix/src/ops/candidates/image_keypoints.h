#pragma once

#include <cmath>
#include "block_extrema.h"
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

    // Only store a linear address for accepted extrema. Stable compaction
    // retains the original tile order, with the maximum before the minimum.
    PM_POINT_HD inline void locate(const float* data, TileGrid grid, Index tile, Index* addresses, bool* keep)
    {
        Index xyz[6];
        bool valid[2];
        tileWinners(data, grid, tile, xyz, valid);
        for (int s = 0; s < 2; ++s)
        {
            keep[2*tile+s] = valid[s];
            if (valid[s])
                addresses[2*tile+s] = (xyz[3*s]*grid.height + xyz[3*s+1])*grid.width + xyz[3*s+2];
        }
    }

    PM_POINT_HD inline bool refine(const float* p, Index address, Index h, Index w, int octave, float* out)
    {
        const Index plane = h*w;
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
        const float x = (ox+float(address%w))+0.5f, y = (oy+float(address/w%h))+0.5f;
        const float level = float(address/plane);
        const float scale = ::expf((level+os)*float(0.6931471805599453/3))*1.6f;
        const float response = p[0]+(gs*os+(gy*oy+gx*ox))*0.5f;
        const float margin = 7*scale;
        if (!(x >= margin && y >= margin && x <= float(w)-margin && y <= float(h)-margin &&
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

#ifdef PLAMATRIX_WITH_CUDA
    void peaksCuda(const Tensor& input, Tensor& mask, Tensor& angles);
    void locateCuda(const Tensor& input, TileGrid grid, Tensor& addresses, Tensor& flags);
    void refineCuda(const Tensor& input, const Tensor& addresses, const Tensor& selected, int octave,
                    Tensor& points, Tensor& flags);
#endif
}
#undef PM_POINT_HD
