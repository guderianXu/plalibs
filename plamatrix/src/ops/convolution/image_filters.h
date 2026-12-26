#pragma once

#include <cmath>
#include "plamatrix/tensor/ops/image_filters.h"

#ifdef __CUDACC__
#define PM_FILTER_HD __host__ __device__
#else
#define PM_FILTER_HD
#endif

namespace plamatrix::internal::filters
{
    struct Kernel
    {
        double weights[33]{};
        int radius = 0;
    };

    template<class T>
    PM_FILTER_HD T convolve(const T* src, Index i, Index axis, Index length, Index stride, const Kernel& k)
    {
        T value = src[i] * T(k.weights[0]);
        for (int j = 1; j <= k.radius; ++j)
        {
            const Index lo = axis < j ? axis : j;
            const Index hi = length - 1 - axis < j ? length - 1 - axis : j;
            const T pair = src[i - lo * stride] + src[i + hi * stride];
            value += pair * T(k.weights[j]);
        }
        return value;
    }

    template<class T>
    PM_FILTER_HD int vote(const T* image, Index h, Index w, const T* frame, T multiplier,
                          int cap, int x, int y, T& weight)
    {
        const T sigma = frame[2] * multiplier;
        if (!(sigma > 0 && sigma < INFINITY && frame[0] >= 0 && frame[0] < w && frame[1] >= 0 && frame[1] < h))
            return -1;
        const int radius = sigma * 3 >= cap ? cap : int(sigma * 3 + T(0.5));
        const Index cx = Index(frame[0]), cy = Index(frame[1]);
        if (x*x + y*y > radius*radius || cx <= radius || cy <= radius ||
            cx >= w - radius - 1 || cy >= h - radius - 1)
            return -1;
        const Index i = (cy + y) * w + cx + x;
        const T gx = image[i+1] - image[i-1], gy = -(image[i+w] - image[i-w]);
        const T angle = ::atan2(gy, gx) + T(3.14159265358979323846);
        if (!(angle >= 0)) return -1;
        const T inverse = T(1) / (sigma * (sigma + sigma));
        const T wx = x == 0 ? T(1) : T(::exp(T(-x*x) * inverse));
        const T wy = y == 0 ? T(1) : T(::exp(T(-y*y) * inverse));
        weight = (wx * wy) * T(::sqrt(gx*gx + gy*gy));
        return int(angle * T(5.729577951308232) + T(0.5)) % 36;
    }

#ifdef PLAMATRIX_WITH_CUDA
    void filterCuda(const Tensor& input, const Kernel* kernels, Tensor* outputs, std::size_t count);
    void histogramCuda(const Tensor& image, const Tensor& frames, double multiplier, int cap, Tensor& out);
#endif
}
#undef PM_FILTER_HD
