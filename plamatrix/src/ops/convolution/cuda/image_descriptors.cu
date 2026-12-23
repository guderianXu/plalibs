#include <algorithm>
#include "../image_descriptors.h"
#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::descriptors
{
    namespace
    {
        __global__ void stackKernel(Layers layers, Index h, Index w, float* dst)
        {
            const int k = blockIdx.y;
            for (Index i = Index(blockIdx.x)*blockDim.x + threadIdx.x; i < h*w; i += Index(gridDim.x)*blockDim.x)
                dst[k*h*w+i] = response(layers.data[k], i, h, w, layers.gain[k]);
        }

        __global__ void describeKernel(const float* image, Index h, Index w, const float* points,
                                       Index count, unsigned char* dst)
        {
            __shared__ float values[1935], sums[90];
            __shared__ Frame f;
            const int t = threadIdx.x;
            for (Index r = blockIdx.x; r < count; r += gridDim.x)
            {
                if (t == 0) f = prepare(points + r*4, h, w);
                __syncthreads();
                for (int j = t; j < 645; j += blockDim.x) sample(image, h, w, f, j, values);
                __syncthreads();
                if (t < 90) sums[t] = cellSum(values, t);
                __syncthreads();
                if (t < 64) dst[r*64+t] = pack(sums, t);
                __syncthreads();
            }
        }
    }

    void stackCuda(const Tensor& image, Layers layers, Tensor& out)
    {
        cuda::DeviceGuard guard(image.device().index());
        auto& execution = *tensor::Access::storage(image).context->execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        const dim3 grid(unsigned(std::min<Index>(65535, (image.numel()-1)/256+1)), unsigned(out.size(0)));
        stackKernel<<<grid,256,0,stream>>>(layers, image.size(0), image.size(1), out.data_ptr<float>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }

    void describeCuda(const Tensor& image, const Tensor& frames, Tensor& out)
    {
        cuda::DeviceGuard guard(image.device().index());
        auto& execution = *tensor::Access::storage(image).context->execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        const auto blocks = unsigned(std::min<Index>(65535, frames.size(0)));
        describeKernel<<<blocks,128,0,stream>>>(image.data_ptr<float>(), image.size(0), image.size(1),
            frames.data_ptr<float>(), frames.size(0), out.data_ptr<unsigned char>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }
}
