#include <algorithm>
#include <climits>

#include "../image_filters.h"
#include "../hct_pyramid.h"
#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::filters
{
    namespace
    {
        // One warp owns a row including its replicated halo. Horizontal results
        // stay in shared memory until all vertical taps have consumed them.
        template<int Radius>
        __global__ void tiledFilter(const float* input, float* output, int h, int w, Kernel k)
        {
            __shared__ float source[8][32 + 2 * Radius];
            __shared__ float rows[32 + 2 * Radius][32];
            const int tx = threadIdx.x, ty = threadIdx.y;
            const int x = int(blockIdx.x) * 32 + tx, y0 = int(blockIdx.y) * 32;
            float* line = source[ty];
            for (int j = ty; j < 32 + 2 * Radius; j += 8)
            {
                const auto* src = input + Index(min(h - 1, max(0, y0 + j - Radius))) * w;
                line[tx] = src[min(w - 1, max(0, x - Radius))];
                if (tx < 2 * Radius)
                    line[tx + 32] = src[min(w - 1, x + 32 - Radius)];
                __syncwarp();
                float value = line[tx + Radius] * float(k.weights[0]);
#pragma unroll
                for (int i = 1; i <= Radius; ++i)
                    value += (line[tx + Radius - i] + line[tx + Radius + i]) * float(k.weights[i]);
                rows[j][tx] = value;
                __syncwarp();
            }
            __syncthreads();
            if (x >= w) return;
#pragma unroll
            for (int j = ty; j < 32; j += 8)
            {
                float value = rows[j + Radius][tx] * float(k.weights[0]);
#pragma unroll
                for (int i = 1; i <= Radius; ++i)
                    value += (rows[j + Radius - i][tx] + rows[j + Radius + i][tx]) * float(k.weights[i]);
                if (y0 + j < h) output[Index(y0 + j) * w + x] = value;
            }
        }

        bool launchTiled(const Tensor& input, Kernel k, Tensor& out, cudaStream_t stream)
        {
            if (input.dtype() != kFloat32 || input.size(0) > 65535 * 32 || input.size(1) > INT_MAX - 64)
                return false;
            const int h = int(input.size(0)), w = int(input.size(1));
            const dim3 grid((w + 31) / 32, (h + 31) / 32), block(32, 8);
            const auto* src = input.data_ptr<float>();
            auto* dst = out.data_ptr<float>();
            switch (k.radius)
            {
            case 5: tiledFilter<5><<<grid, block, 0, stream>>>(src, dst, h, w, k); break;
            case 7: tiledFilter<7><<<grid, block, 0, stream>>>(src, dst, h, w, k); break;
            case 8: tiledFilter<8><<<grid, block, 0, stream>>>(src, dst, h, w, k); break;
            case 10: tiledFilter<10><<<grid, block, 0, stream>>>(src, dst, h, w, k); break;
            default: return false;
            }
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            return true;
        }

        template<class T, bool Horizontal>
        __global__ void filter(const T* input, T* output, Index h, Index w, Kernel k)
        {
            for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < h*w; i += Index(blockDim.x)*gridDim.x)
                output[i] = convolve(input, i, Horizontal ? i % w : i / w,
                                     Horizontal ? w : h, Horizontal ? 1 : w, k);
        }

        template<class T, class Images>
        __global__ void histogram(Images images, const T* frames, Index count, int stride,
                                  T multiplier, int max_radius, T* output)
        {
            __shared__ int bins[41*41];
            __shared__ T weights[41*41];
            for (Index row = blockIdx.x; row < count; row += gridDim.x)
            {
                const T* frame = frames + stride * row;
                const auto plane = images.get(frame);
                if (!plane.data)
                {
                    if (threadIdx.x < 36) output[36 * row + threadIdx.x] = 0;
                    continue;
                }
                // A smaller square omits only zero votes and preserves their row-major order.
                const T radius = frame[2] * multiplier * T(3);
                const int cap = radius >= 0 && radius < max_radius ? int(radius + T(0.5)) : max_radius;
                const int side = 2 * cap + 1, samples = side * side;
                for (int j = threadIdx.x; j < samples; j += blockDim.x)
                {
                    T weight{};
                    bins[j] = vote(plane.data, plane.height, plane.width, frame, multiplier, cap,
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

    void filterCuda(const Tensor& input, const Kernel* kernels, Tensor* outputs, std::size_t count)
    {
        cuda::DeviceGuard guard(input.device().index());
        auto& context = *tensor::Access::storage(input).context;
        auto lock = context.acquire();
        auto& execution = *context.execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        Tensor temp;
        try
        {
            // Stream order resolves dependencies between levels. Keep all inputs
            // alive until the final synchronization, including on launch failure.
            for (std::size_t i = 0; i < count; ++i)
            {
                const auto& src = i ? outputs[i - 1] : input;
                if (launchTiled(src, kernels[i], outputs[i], stream)) continue;
                if (!temp.defined()) temp = tensor::emptyForWrite(input.sizes(), input.options());
                if (input.dtype() == kFloat32) launchFilter<float>(src, kernels[i], temp, outputs[i], stream);
                else launchFilter<double>(src, kernels[i], temp, outputs[i], stream);
            }
            execution.synchronize();
        }
        catch (...)
        {
            try { execution.synchronize(); } catch (...) {}
            throw;
        }
    }

    void histogramCuda(const Tensor& input, const Tensor& points, double multiplier, int cap, Tensor& out)
    {
        cuda::DeviceGuard guard(input.device().index());
        auto& execution = *tensor::Access::storage(input).context->execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        const auto h = input.size(0), w = input.size(1), n = points.size(0);
        const auto blocks = unsigned(std::min<Index>(65535, n));
        if (input.dtype() == kFloat32)
            histogram<<<blocks,128,0,stream>>>(images::Plane<float>{input.data_ptr<float>(), h, w},
                                               points.data_ptr<float>(), n, 3, float(multiplier), cap,
                                               out.data_ptr<float>());
        else
            histogram<<<blocks,128,0,stream>>>(images::Plane<double>{input.data_ptr<double>(), h, w},
                                               points.data_ptr<double>(), n, 3, multiplier, cap,
                                               out.data_ptr<double>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }
}

namespace plamatrix::internal::images
{
    void histogramCuda(Pyramid pyramid, const Tensor& points, Tensor& out)
    {
        cuda::DeviceGuard guard(points.device().index());
        auto& context = *tensor::Access::storage(points).context;
        auto lock = context.acquire();
        auto& execution = *context.execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        const auto blocks = unsigned(std::min<Index>(65535, points.size(0)));
        filters::histogram<<<blocks, 128, 0, stream>>>(pyramid, points.data_ptr<float>(), points.size(0),
                                                        9, 1.5f, 20, out.data_ptr<float>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }
}
