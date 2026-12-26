#include <algorithm>
#include "../image_descriptors.h"
#include "../hct_pyramid.h"
#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::descriptors
{
    namespace
    {
        __global__ void stackKernel(Layers layers, Index h, Index w, float* dst)
        {
            const int k = blockIdx.z;
            // Static subscripts keep the layer table in kernel parameter memory.
            const float* p = nullptr;
            float gain = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                if (i == k)
                {
                    p = layers.data[i];
                    gain = layers.gain[i];
                }
            }
            dst += k * h * w;
            for (Index y = Index(blockIdx.y) * blockDim.y + threadIdx.y; y < h; y += Index(gridDim.y) * blockDim.y)
            {
                for (Index x = Index(blockIdx.x) * blockDim.x + threadIdx.x; x < w; x += Index(gridDim.x) * blockDim.x)
                {
                    const Index i = y * w + x;
                    dst[i] = (x > 0 && x + 1 < w && y > 0 && y + 1 < h)
                        ? interiorResponse(p, i, w, gain) : 0.f;
                }
            }
        }

        template<class Images>
        __global__ void describeKernel(Images images, const float* points, Index count, int stride, unsigned char* dst)
        {
            __shared__ float values[1935], sums[90];
            __shared__ Frame f;
            const int t = threadIdx.x;
            for (Index r = blockIdx.x; r < count; r += gridDim.x)
            {
                const auto* row = points + r * stride;
                const auto plane = images.get(row);
                if (!plane.data)
                {
                    if (t < 64) dst[r * 64 + t] = 0;
                    continue;
                }
                if (t == 0) f = prepare(row, plane.height, plane.width);
                __syncthreads();
                for (int j = t; j < 645; j += blockDim.x)
                    sample(plane.data, plane.height, plane.width, f, j, values);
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
        const dim3 block(64, 4);
        const dim3 grid(unsigned(std::min<Index>(65535, (image.size(1) - 1) / block.x + 1)),
                        unsigned(std::min<Index>(65535, (image.size(0) - 1) / block.y + 1)), unsigned(out.size(0)));
        stackKernel<<<grid, block, 0, stream>>>(layers, image.size(0), image.size(1), out.data_ptr<float>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }

    void describeCuda(const Tensor& image, const Tensor& frames, Tensor& out)
    {
        cuda::DeviceGuard guard(image.device().index());
        auto& execution = *tensor::Access::storage(image).context->execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        const auto blocks = unsigned(std::min<Index>(65535, frames.size(0)));
        const images::Plane<float> plane{image.data_ptr<float>(), image.size(0), image.size(1)};
        describeKernel<<<blocks,128,0,stream>>>(plane, frames.data_ptr<float>(), frames.size(0), 4,
                                                 out.data_ptr<unsigned char>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }
}

namespace plamatrix::internal::images
{
    void describeCuda(Pyramid pyramid, const Tensor& points, Tensor& out)
    {
        cuda::DeviceGuard guard(points.device().index());
        auto& context = *tensor::Access::storage(points).context;
        auto lock = context.acquire();
        auto& execution = *context.execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        const auto blocks = unsigned(std::min<Index>(65535, points.size(0)));
        descriptors::describeKernel<<<blocks, 128, 0, stream>>>(pyramid, points.data_ptr<float>(), points.size(0),
                                                                 9, out.data_ptr<unsigned char>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }
}
