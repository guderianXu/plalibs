#pragma once

#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "kernels.h"

namespace placv::gpu
{
    __device__ inline double load(View image, std::size_t index)
    {
        switch (image.type)
        {
        case PixelType::UInt8:
            return static_cast<const std::uint8_t*>(image.data)[index];
        case PixelType::UInt16:
            return static_cast<const std::uint16_t*>(image.data)[index];
        case PixelType::Int8:
        case PixelType::Int16:
        case PixelType::Int32:
            return static_cast<const std::int32_t*>(image.data)[index];
        case PixelType::UInt32:
            return static_cast<double>(static_cast<const std::int64_t*>(image.data)[index]);
        case PixelType::Float32:
            return static_cast<const float*>(image.data)[index];
        case PixelType::Float64:
            return static_cast<const double*>(image.data)[index];
        }
        return nan("");
    }
    __device__ inline double saturated(double value, double low, double high)
    {
        return isnan(value) ? 0 : fmin(high, fmax(low, round(value)));
    }
    __device__ inline void store(View image, std::size_t index, double value)
    {
        switch (image.type)
        {
        case PixelType::UInt8:
            static_cast<std::uint8_t*>(image.data)[index] = static_cast<std::uint8_t>(saturated(value, 0, 255));
            break;
        case PixelType::Int8:
            static_cast<std::int32_t*>(image.data)[index] = static_cast<std::int32_t>(saturated(value, -128, 127));
            break;
        case PixelType::UInt16:
            static_cast<std::uint16_t*>(image.data)[index] = static_cast<std::uint16_t>(saturated(value, 0, 65535));
            break;
        case PixelType::Int16:
            static_cast<std::int32_t*>(image.data)[index] = static_cast<std::int32_t>(saturated(value, -32768, 32767));
            break;
        case PixelType::Int32:
            static_cast<std::int32_t*>(image.data)[index] =
                static_cast<std::int32_t>(saturated(value, -2147483648.0, 2147483647.0));
            break;
        case PixelType::UInt32:
            static_cast<std::int64_t*>(image.data)[index] =
                static_cast<std::int64_t>(saturated(value, 0, 4294967295.0));
            break;
        case PixelType::Float32:
            static_cast<float*>(image.data)[index] =
                value > FLT_MAX ? CUDART_INF_F : (value < -FLT_MAX ? -CUDART_INF_F : static_cast<float>(value));
            break;
        case PixelType::Float64:
            static_cast<double*>(image.data)[index] = value;
            break;
        }
    }
    __device__ inline std::size_t fold(long long position, std::size_t size, BorderMode border)
    {
        if (size == 1)
        {
            return 0;
        }
        if (border == BorderMode::Replicate)
        {
            return static_cast<std::size_t>(max(0LL, min(position, static_cast<long long>(size) - 1)));
        }
        const long long period = 2 * (static_cast<long long>(size) - 1);
        long long wrapped = position % period;
        if (wrapped < 0)
        {
            wrapped += period;
        }
        return static_cast<std::size_t>(wrapped < static_cast<long long>(size) ? wrapped : period - wrapped);
    }
    __device__ inline double lerp(double left, double right, double fraction)
    {
        if (fraction == 0)
        {
            return left;
        }
        if (fraction == 1)
        {
            return right;
        }
        if (!isfinite(left) || !isfinite(right) || (left <= 0 && right >= 0) || (left >= 0 && right <= 0))
        {
            return (1 - fraction) * left + fraction * right;
        }
        const double value = left + fraction * (right - left);
        return right > left ? fmin(value, right) : fmax(value, right);
    }
    __device__ inline double normalize(double position, std::size_t size, BorderMode border)
    {
        if (border == BorderMode::Replicate)
        {
            return fmin(fmax(position, 0.0), static_cast<double>(size - 1));
        }
        if (border == BorderMode::Reflect101)
        {
            if (size == 1)
            {
                return 0;
            }
            const double period = 2 * static_cast<double>(size - 1);
            position = fmod(position, period);
            if (position < 0)
            {
                position += period;
            }
            return position > static_cast<double>(size - 1) ? period - position : position;
        }
        return position;
    }
    __device__ inline double sampleAt(View source, double x, double y, std::size_t band, double background)
    {
        if (x < 0 || y < 0 || x >= static_cast<double>(source.width) || y >= static_cast<double>(source.height))
        {
            return background;
        }
        return load(source,
                    (static_cast<std::size_t>(y) * source.width + static_cast<std::size_t>(x)) * source.bands + band);
    }
    __device__ inline double sample(View source,
                                    double x,
                                    double y,
                                    std::size_t band,
                                    Interpolation interpolation,
                                    BorderMode border,
                                    double background)
    {
        if (!isfinite(x) || !isfinite(y))
        {
            return background;
        }
        x = normalize(x, source.width, border);
        y = normalize(y, source.height, border);
        if (interpolation == Interpolation::Nearest)
        {
            return sampleAt(source, floor(x + .5), floor(y + .5), band, background);
        }
        const double left = floor(x), top = floor(y), fx = x - left, fy = y - top;
        // Reflection/replication is per neighbour, including the last pixel.
        const double right = normalize(left + 1, source.width, border);
        const double bottom = normalize(top + 1, source.height, border);
        const double a = sampleAt(source, left, top, band, background);
        const double b = sampleAt(source, right, top, band, background);
        const double c = sampleAt(source, left, bottom, band, background);
        const double d = sampleAt(source, right, bottom, band, background);
        return lerp(lerp(a, b, fx), lerp(c, d, fx), fy);
    }
    inline unsigned blocks(View view)
    {
        const std::size_t count = view.width * view.height * view.bands;
        const std::size_t needed = (count - 1) / 256 + 1;
        return static_cast<unsigned>(needed > 4096 ? 4096 : needed);
    }
    inline void complete(const char* operation)
    {
        cudaError_t status = cudaGetLastError();
        if (status == cudaSuccess)
        {
            status = cudaDeviceSynchronize();
        }
        if (status != cudaSuccess)
        {
            throw DeviceError(std::string("PlaCV CUDA ") + operation + ": " + cudaGetErrorString(status));
        }
    }
} // namespace placv::gpu
