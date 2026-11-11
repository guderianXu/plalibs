#include "device.cuh"

namespace placv::gpu
{
    __global__ void pointKernel(View source, View destination, int operation, double a, double b, ThresholdMode mode)
    {
        const std::size_t count = destination.width * destination.height * destination.bands;
        for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x)
        {
            const double value = load(source, i);
            double result = value;
            if (operation == 0)
            {
                if (a != 1 || b != 0)
                {
                    result = value * a + b;
                }
            }
            else if (!isnan(value))
            {
                const bool above = value > a;
                switch (mode)
                {
                case ThresholdMode::Binary:
                    result = above ? b : 0;
                    break;
                case ThresholdMode::BinaryInverse:
                    result = above ? 0 : b;
                    break;
                case ThresholdMode::Truncate:
                    result = above ? a : value;
                    break;
                case ThresholdMode::ToZero:
                    result = above ? value : 0;
                    break;
                case ThresholdMode::ToZeroInverse:
                    result = above ? 0 : value;
                    break;
                }
            }
            store(destination, i, result);
        }
    }
    void launchPoint(View source, View destination, int operation, double scale, double offset, ThresholdMode mode)
    {
        if (operation == 0 && scale == 1 && offset == 0 && source.type == destination.type)
        {
            const std::size_t size = source.type == PixelType::UInt32 || source.type == PixelType::Float64
                                         ? 8
                                         : (source.type == PixelType::UInt8    ? 1
                                            : source.type == PixelType::UInt16 ? 2
                                                                               : 4);
            const cudaError_t status = cudaMemcpy(destination.data,
                                                  source.data,
                                                  source.width * source.height * source.bands * size,
                                                  cudaMemcpyDeviceToDevice);
            if (status != cudaSuccess)
            {
                throw DeviceError(std::string("PlaCV CUDA image copy: ") + cudaGetErrorString(status));
            }
            complete("image copy synchronization");
            return;
        }
        pointKernel<<<blocks(destination), 256>>>(source, destination, operation, scale, offset, mode);
        complete("point operation");
    }
    __global__ void
    horizontalKernel(View source, View scratch, const double* weights, std::size_t size, BorderMode border)
    {
        const std::size_t count = scratch.width * scratch.height * scratch.bands;
        for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x)
        {
            const std::size_t band = i % source.bands, x = i / source.bands % source.width,
                              y = i / source.bands / source.width;
            double value = 0;
            for (std::size_t k = 0; k < size; ++k)
            {
                if (weights[k] == 0)
                {
                    continue;
                }
                const std::size_t sx =
                    fold(static_cast<long long>(x) + static_cast<long long>(k) - static_cast<long long>(size / 2),
                         source.width,
                         border);
                value += weights[k] * load(source, (y * source.width + sx) * source.bands + band);
            }
            store(scratch, i, value);
        }
    }
    __global__ void verticalKernel(
        View scratch, View output, const double* weights, std::size_t size, BorderMode border, bool downsample)
    {
        const std::size_t count = output.width * output.height * output.bands;
        for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
             i += static_cast<std::size_t>(blockDim.x) * gridDim.x)
        {
            const std::size_t band = i % output.bands;
            const std::size_t x = (i / output.bands % output.width) * (downsample ? 2 : 1);
            const std::size_t y = (i / output.bands / output.width) * (downsample ? 2 : 1);
            double value = 0;
            for (std::size_t k = 0; k < size; ++k)
            {
                if (weights[k] == 0)
                {
                    continue;
                }
                const std::size_t sy =
                    fold(static_cast<long long>(y) + static_cast<long long>(k) - static_cast<long long>(size / 2),
                         scratch.height,
                         border);
                value += weights[k] * load(scratch, (sy * scratch.width + x) * scratch.bands + band);
            }
            store(output, i, value);
        }
    }
    void launchFilter(View source,
                      View destination,
                      View intermediate,
                      const double* weights,
                      std::size_t size,
                      BorderMode border,
                      bool downsample)
    {
        horizontalKernel<<<blocks(intermediate), 256>>>(source, intermediate, weights, size, border);
        complete("horizontal filter");
        verticalKernel<<<blocks(destination), 256>>>(intermediate, destination, weights, size, border, downsample);
        complete("vertical filter");
    }
} // namespace placv::gpu
