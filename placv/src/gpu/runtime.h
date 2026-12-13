#pragma once

#include <exception>
#include <string>
#include <cuda_runtime.h>

#include "storage.h"
#include "kernels.h"

namespace placv::gpu
{
    namespace pm = plamatrix::v1;
    inline void check(cudaError_t status, const char* operation)
    {
        if (status != cudaSuccess)
        {
            throw DeviceError(std::string("PlaCV CUDA ") + operation + ": " + cudaGetErrorString(status));
        }
    }
    // Restore the caller's selected device on success and failure.
    template <typename Function> void onDevice(int device, Function function)
    {
        int previous = -1;
        check(cudaGetDevice(&previous), "query current device");
        check(cudaSetDevice(device), "select device");
        try
        {
            try
            {
                function();
            }
            catch (const Error&)
            {
                throw;
            }
            catch (const std::bad_alloc&)
            {
                throw;
            }
            catch (const std::length_error&)
            {
                throw;
            }
            catch (const std::exception& error)
            {
                std::throw_with_nested(DeviceError(std::string("PlaCV GPU backend: ") + error.what()));
            }
        }
        catch (...)
        {
            const cudaError_t restore_status = cudaSetDevice(previous);
            if (restore_status != cudaSuccess)
            {
                std::throw_with_nested(
                    DeviceError(std::string("PlaCV CUDA restore device: ") + cudaGetErrorString(restore_status)));
            }
            throw;
        }
        check(cudaSetDevice(previous), "restore device");
    }
    inline void validateContext(const GpuImage& source, const GpuContext& context)
    {
        const detail::GpuStorage& storage = detail::GpuAccess::get(source);
        if (context.deviceIndex && *context.deviceIndex < 0)
        {
            throw ArgumentError("GPU device index must be nonnegative");
        }
        if (context.deviceIndex && *context.deviceIndex != storage.device)
        {
            throw DeviceError("GPU context device does not match the resident source device");
        }
    }
    pm::ScalarType scalarType(PixelType type);
    void validateInfo(const ImageInfo& info);
    GpuImage allocate(const ImageInfo& info, int device);
    // Called only after validating parameters. Fresh output is committed after success.
    template <typename Function>
    void output(const GpuImage& source, GpuImage& destination, const ImageInfo& info, Function function)
    {
        const detail::GpuStorage& input = detail::GpuAccess::get(source);
        if (&source == &destination)
        {
            throw ArgumentError("GPU source and destination must not alias");
        }
        validateInfo(info);
        if (!destination.empty() && destination.info() == info && destination.deviceIndex() == input.device)
        {
            onDevice(input.device, [&]() -> void { function(destination); });
        }
        else
        {
            GpuImage replacement = allocate(info, input.device);
            onDevice(input.device, [&]() -> void { function(replacement); });
            destination = std::move(replacement);
        }
    }
    View view(const GpuImage& image);
} // namespace placv::gpu
