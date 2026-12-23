#include <algorithm>
#include "image_keypoints.h"
#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::candidates
{
    namespace
    {
        __global__ void peakKernel(const float* input, Index n, bool* mask, float* angles)
        {
            for (Index i = Index(blockIdx.x)*blockDim.x+threadIdx.x; i < n; i += Index(gridDim.x)*blockDim.x)
                peaks(input+36*i, mask+36*i, angles+36*i);
        }

        __global__ void locateKernel(const float* input, TileGrid grid, Index* addresses, bool* flags)
        {
            for (Index i = Index(blockIdx.x)*blockDim.x+threadIdx.x; i < grid.count; i += Index(gridDim.x)*blockDim.x)
                locate(input, grid, i, addresses, flags);
        }

        __global__ void refineKernel(const float* input, Index h, Index w, const Index* addresses,
                                     const Index* selected, Index n, int octave, float* points, bool* keep)
        {
            for (Index i = Index(blockIdx.x)*blockDim.x+threadIdx.x; i < n; i += Index(gridDim.x)*blockDim.x)
            {
                const Index address = addresses[selected[i]];
                keep[i] = refine(input+address, address, h, w, octave, points+9*i);
            }
        }

        unsigned blocks(Index n)
        {
            return unsigned(std::min<Index>((n-1)/128+1, 65535));
        }
    }

    void peaksCuda(const Tensor& input, Tensor& mask, Tensor& angles)
    {
        cuda::DeviceGuard guard(input.device().index());
        auto& execution = *tensor::Access::storage(input).context->execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        peakKernel<<<blocks(input.size(0)),128,0,stream>>>(input.data_ptr<float>(), input.size(0),
            mask.data_ptr<bool>(), angles.data_ptr<float>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }

    void locateCuda(const Tensor& input, TileGrid grid, Tensor& addresses, Tensor& flags)
    {
        cuda::DeviceGuard guard(input.device().index());
        auto& execution = *tensor::Access::storage(input).context->execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        locateKernel<<<blocks(grid.count),128,0,stream>>>(input.data_ptr<float>(), grid,
            addresses.data_ptr<Index>(), flags.data_ptr<bool>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }

    void refineCuda(const Tensor& input, const Tensor& addresses, const Tensor& selected, int octave,
                    Tensor& points, Tensor& flags)
    {
        cuda::DeviceGuard guard(input.device().index());
        auto& execution = *tensor::Access::storage(input).context->execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        refineKernel<<<blocks(selected.numel()),128,0,stream>>>(input.data_ptr<float>(), input.size(1), input.size(2),
            addresses.data_ptr<Index>(), selected.data_ptr<Index>(), selected.numel(), octave,
            points.data_ptr<float>(), flags.data_ptr<bool>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }
}
