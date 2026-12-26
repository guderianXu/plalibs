#pragma once

#include "plamatrix/tensor/ops/hct_pyramid.h"

#ifdef __CUDACC__
#define PM_PLANE_HD __host__ __device__
#else
#define PM_PLANE_HD
#endif

namespace plamatrix::internal::images
{
    template<class T>
    struct Plane
    {
        const T* data;
        Index height, width;

        PM_PLANE_HD Plane get(const T*) const { return *this; }
    };

    struct Pyramid
    {
        Plane<float> planes[18]{};
        int octaves = 0;

        PM_PLANE_HD Plane<float> get(const float* row) const
        {
            const float octave = row[6], level = row[5];
            if (!(octave >= 0 && octave < octaves && level >= 1 && level <= 3 &&
                  octave == int(octave) && level == int(level)))
                return {};
            return planes[3 * int(octave) + int(level) - 1];
        }
    };

#ifdef PLAMATRIX_WITH_CUDA
    void histogramCuda(Pyramid pyramid, const Tensor& points, Tensor& out);
    void describeCuda(Pyramid pyramid, const Tensor& points, Tensor& out);
#endif
}
#undef PM_PLANE_HD
