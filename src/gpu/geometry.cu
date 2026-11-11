#include "device.cuh"

namespace placv::gpu
{
    __global__ void resizeKernel(View source, View output, Interpolation interpolation)
    {
        const std::size_t count = output.width * output.height * output.bands;
        const double sx = static_cast<double>(source.width) / static_cast<double>(output.width);
        const double sy = static_cast<double>(source.height) / static_cast<double>(output.height);
        for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x)
        {
            const std::size_t x = i / output.bands % output.width, y = i / output.bands / output.width;
            const double px = interpolation == Interpolation::Nearest ? floor(static_cast<double>(x) * sx)
                                                                      : (static_cast<double>(x) + .5) * sx - .5;
            const double py = interpolation == Interpolation::Nearest ? floor(static_cast<double>(y) * sy)
                                                                      : (static_cast<double>(y) + .5) * sy - .5;
            store(output, i, sample(source, px, py, i % output.bands, interpolation, BorderMode::Replicate, 0));
        }
    }
    void launchResize(View source, View destination, Interpolation interpolation)
    {
        if (source.width == destination.width && source.height == destination.height)
        {
            launchPoint(source, destination, 0, 1, 0);
            return;
        }
        resizeKernel<<<blocks(destination), 256>>>(source, destination, interpolation);
        complete("resize");
    }
    __global__ void remapKernel(View source,
                                View map_x,
                                View map_y,
                                View output,
                                Interpolation interpolation,
                                BorderMode border,
                                double background)
    {
        const std::size_t count = output.width * output.height * output.bands;
        for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x)
        {
            const std::size_t pixel = i / output.bands;
            store(output,
                  i,
                  sample(source,
                         load(map_x, pixel),
                         load(map_y, pixel),
                         i % output.bands,
                         interpolation,
                         border,
                         background));
        }
    }
    void launchRemap(View source,
                     View map_x,
                     View map_y,
                     View destination,
                     Interpolation interpolation,
                     BorderMode border,
                     double background)
    {
        remapKernel<<<blocks(destination), 256>>>(source, map_x, map_y, destination, interpolation, border, background);
        complete("remap");
    }
    __global__ void warpKernel(
        View source, View output, Matrix inverse, Interpolation interpolation, BorderMode border, double background)
    {
        const std::size_t count = output.width * output.height * output.bands;
        for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x)
        {
            const double x = static_cast<double>(i / output.bands % output.width);
            const double y = static_cast<double>(i / output.bands / output.width);
            const double* m = inverse.values;
            const double divisor = m[6] * x + m[7] * y + m[8];
            const double sx = divisor == 0 ? nan("") : (m[0] * x + m[1] * y + m[2]) / divisor;
            const double sy = divisor == 0 ? nan("") : (m[3] * x + m[4] * y + m[5]) / divisor;
            store(output, i, sample(source, sx, sy, i % output.bands, interpolation, border, background));
        }
    }
    void launchWarp(View source,
                    View destination,
                    Matrix inverse,
                    Interpolation interpolation,
                    BorderMode border,
                    double background)
    {
        warpKernel<<<blocks(destination), 256>>>(source, destination, inverse, interpolation, border, background);
        complete("warp");
    }
} // namespace placv::gpu
