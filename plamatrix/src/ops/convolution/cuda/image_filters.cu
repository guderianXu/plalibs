#include <algorithm>

#include "../image_filters.h"
#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::filters
{
    namespace
    {
        template<class T, bool Horizontal>
        __global__ void filter(const T* input, T* output, Index h, Index w, Kernel k)
        {
            for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < h*w; i += Index(blockDim.x)*gridDim.x)
                output[i] = convolve(input, i, Horizontal ? i % w : i / w,
                                     Horizontal ? w : h, Horizontal ? 1 : w, k);
        }

        template<class T>
        __global__ void histogram(const T* image, Index h, Index w, const T* frames, Index count,
                                  T multiplier, int cap, T* output)
        {
            __shared__ int bins[41*41];
            __shared__ T weights[41*41];
            const int side = 2*cap + 1, samples = side*side;
            for (Index row = blockIdx.x; row < count; row += gridDim.x)
            {
                for (int j = threadIdx.x; j < samples; j += blockDim.x)
                {
                    T weight{};
                    bins[j] = vote(image, h, w, frames + 3*row, multiplier, cap,
                                   j % side - cap, j / side - cap, weight);
                    weights[j] = weight;
                }
                __syncthreads();
                // One owner per bin preserves the source order of scatter_add without atomics.
                if (threadIdx.x < 36)
                {
                    T sum = 0;
                    for (int j = 0; j < samples; ++j)
                        if (bins[j] == int(threadIdx.x)) sum += weights[j];
                    output[36*row + threadIdx.x] = sum;
                }
                __syncthreads();
            }
        }

        template<class T>
        void launchFilter(const Tensor& input, Kernel k, Tensor& temp, Tensor& out, cudaStream_t stream)
        {
            const auto blocks = unsigned(std::min<Index>(65535, (input.numel()-1)/256 + 1));
            const auto h = input.size(0), w = input.size(1);
            filter<T,true><<<blocks,256,0,stream>>>(input.data_ptr<T>(), temp.data_ptr<T>(), h, w, k);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            filter<T,false><<<blocks,256,0,stream>>>(temp.data_ptr<T>(), out.data_ptr<T>(), h, w, k);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }
    }

    void filterCuda(const Tensor& input, Kernel k, Tensor& temp, Tensor& out)
    {
        cuda::DeviceGuard guard(input.device().index());
        auto& execution = *tensor::Access::storage(input).context->execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        if (input.dtype() == kFloat32) launchFilter<float>(input, k, temp, out, stream);
        else launchFilter<double>(input, k, temp, out, stream);
        execution.synchronize();
    }

    void histogramCuda(const Tensor& input, const Tensor& points, double multiplier, int cap, Tensor& out)
    {
        cuda::DeviceGuard guard(input.device().index());
        auto& execution = *tensor::Access::storage(input).context->execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        const auto h = input.size(0), w = input.size(1), n = points.size(0);
        const auto blocks = unsigned(std::min<Index>(65535, n));
        if (input.dtype() == kFloat32)
            histogram<<<blocks,128,0,stream>>>(input.data_ptr<float>(), h, w, points.data_ptr<float>(),
                                               n, float(multiplier), cap, out.data_ptr<float>());
        else
            histogram<<<blocks,128,0,stream>>>(input.data_ptr<double>(), h, w, points.data_ptr<double>(),
                                               n, multiplier, cap, out.data_ptr<double>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }
}
