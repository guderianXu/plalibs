#pragma once

#include "placv/gpu.h"

namespace placv::gpu
{
    struct View
    {
        void* data;
        std::size_t width, height, bands;
        PixelType type;
    };
    struct Matrix
    {
        double values[9];
    };
    void launchPoint(View source,
                     View destination,
                     int operation,
                     double scale,
                     double offset,
                     ThresholdMode mode = ThresholdMode::Binary);
    void launchFilter(View source,
                      View destination,
                      View intermediate,
                      const double* weights,
                      std::size_t size,
                      BorderMode border,
                      bool downsample);
    void launchResize(View source, View destination, Interpolation interpolation);
    void launchRemap(View source,
                     View map_x,
                     View map_y,
                     View destination,
                     Interpolation interpolation,
                     BorderMode border,
                     double background);
    void launchWarp(View source,
                    View destination,
                    Matrix inverse,
                    Interpolation interpolation,
                    BorderMode border,
                    double background);
} // namespace placv::gpu
