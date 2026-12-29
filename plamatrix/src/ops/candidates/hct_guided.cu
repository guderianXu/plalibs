#include <algorithm>
#include <cstdint>

#include "hct_guided.h"
#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::matching
{
    namespace
    {
        constexpr int WARPS = 4;

        // A contiguous narrow view need not start at an aligned allocation.
        template<bool Aligned>
        __device__ uint4 load(const std::uint8_t* p)
        {
            if constexpr (Aligned) return *reinterpret_cast<const uint4*>(p);
            uint4 value;
            memcpy(&value, p, sizeof(value));
            return value;
        }

        __global__ void windowKernel(HctGuidedGrid grid, const float* sums, int cells,
                                     const int* offsets, int* windows)
        {
            for (int i = int(blockIdx.x * blockDim.x + threadIdx.x); i < cells; i += int(blockDim.x * gridDim.x))
            {
                int row[12]{};
                guidedWindows(grid, sums, cells, offsets, i, row);
                #pragma unroll
                for (int k = 0; k < 12; ++k) windows[12 * i + k] = row[k];
            }
        }

        template<bool Aligned>
        __global__ void guidedKernel(const std::uint8_t* queries, const std::uint8_t* targets, const int* spans,
                                     Index count, int size, float ratio, int* output,
                                     const int* codes, int windows)
        {
            const int lane = threadIdx.x % 32;
            for (Index i = Index(blockIdx.x) * WARPS + threadIdx.x / 32; i < count; i += Index(gridDim.x) * WARPS)
            {
                const Index code = codes ? codes[i] : i;
                const auto* row = !codes || (code >= 0 && code < windows) ? spans + 6 * code : nullptr;
                GuidedBest best;
                if (row && validRanges(row, size))
                {
                    uint4 query[4];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p)
                        query[p] = load<Aligned>(queries + i * 64 + p * 16);
                    for (int k = 0; k < 6; k += 2)
                    {
                        for (Index j = Index(row[k]) + lane; j < row[k + 1]; j += 32)
                        {
                            int distance = 0;
                            #pragma unroll
                            for (int p = 0; p < 4; ++p)
                            {
                                const auto a = query[p], b = load<Aligned>(targets + j * 64 + p * 16);
                                distance += __popc(a.x ^ b.x) + __popc(a.y ^ b.y) +
                                            __popc(a.z ^ b.z) + __popc(a.w ^ b.w);
                            }
                            best.consider(static_cast<int>(j), distance);
                        }
                    }
                    // Retain duplicates across lanes. Two equal winners fail the ratio test.
                    for (int step = 16; step > 0; step /= 2)
                    {
                        const int index = __shfl_down_sync(0xffffffffu, best.row, step);
                        const int first = __shfl_down_sync(0xffffffffu, best.first, step);
                        const int second = __shfl_down_sync(0xffffffffu, best.second, step);
                        best.consider(index, first);
                        best.second = min(best.second, second);
                    }
                }
                if (lane == 0) best.write(output + 3 * i, ratio);
            }
        }

        void launch(const Tensor& queries, const Tensor& targets, const Tensor& ranges, float ratio,
                    Tensor& result, cudaStream_t stream, const int* codes)
        {
            const auto* q = queries.data_ptr<std::uint8_t>();
            const auto* t = targets.numel() ? targets.data_ptr<std::uint8_t>() : nullptr;
            const auto* r = ranges.data_ptr<int>();
            const int windows = codes ? int(ranges.size(0)) : 0;
            const Index n = queries.size(0);
            const int m = static_cast<int>(targets.size(0));
            const auto blocks = static_cast<unsigned>(std::min<Index>(65535, (n - 1) / WARPS + 1));
            if ((reinterpret_cast<std::uintptr_t>(q) | reinterpret_cast<std::uintptr_t>(t)) % 16 == 0)
                guidedKernel<true><<<blocks, 32 * WARPS, 0, stream>>>(q, t, r, n, m, ratio, result.data_ptr<int>(),
                                                                      codes, windows);
            else
                guidedKernel<false><<<blocks, 32 * WARPS, 0, stream>>>(q, t, r, n, m, ratio, result.data_ptr<int>(),
                                                                      codes, windows);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        }
    }

    void guidedCuda(const Tensor& queries, const Tensor& targets, const Tensor& ranges, float ratio, Tensor& result)
    {
        cuda::DeviceGuard guard(queries.device().index());
        auto& context = *tensor::Access::storage(queries).context;
        auto lock = context.acquire();
        auto& execution = *context.execution;
        launch(queries, targets, ranges, ratio, result, cuda::NativeAccess::stream(execution), nullptr);
        execution.synchronize();
    }

    namespace
    {
        void enqueueGrid(const Tensor& queries, const Tensor& targets, const Tensor& codes, const Tensor& offsets,
                         const Tensor& sums, const HctGuidedGrid& grid, float ratio, Tensor& workspace,
                         Tensor result, cudaStream_t stream)
        {
            if (!queries.size(0)) return;
            const int cells = static_cast<int>(sums.size(0));
            // A shorter second pass must not read windows from the previous pass.
            auto windows = workspace.narrow(0, 0, 2 * cells);
            const int blocks = std::min(65535, (cells + 127) / 128);
            windowKernel<<<blocks, 128, 0, stream>>>(grid, sums.data_ptr<float>(), cells, offsets.data_ptr<int>(),
                                                     windows.data_ptr<int>());
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            launch(queries, targets, windows, ratio, result, stream, codes.data_ptr<int>());
        }
    }

    void guidedPairCuda(const HctGuidedSide& first, const HctGuidedSide& second, float ratio, Tensor& result)
    {
        cuda::DeviceGuard guard(result.device().index());
        const auto cells = std::max(first.sums.size(0), second.sums.size(0));
        auto workspace = tensor::emptyForWrite({2 * cells, 6}, result.options());
        auto& context = *tensor::Access::storage(result).context;
        auto lock = context.acquire();
        auto& execution = *context.execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        const auto run = [&](const HctGuidedSide& a, const HctGuidedSide& b, Index begin)
        {
            enqueueGrid(a.descriptors, b.descriptors, a.codes, b.offsets, a.sums, a.grid, ratio, workspace,
                        result.narrow(0, begin, a.descriptors.size(0)), stream);
        };
        run(first, second, 0);
        run(second, first, first.descriptors.size(0));
        execution.synchronize();
    }

    void guidedGridCuda(const Tensor& queries, const Tensor& targets, const Tensor& codes, const Tensor& offsets,
                        const Tensor& sums, const HctGuidedGrid& grid, float ratio, Tensor& result)
    {
        cuda::DeviceGuard guard(queries.device().index());
        auto workspace = tensor::emptyForWrite({2 * sums.size(0), 6}, codes.options());
        auto& context = *tensor::Access::storage(queries).context;
        auto lock = context.acquire();
        auto& execution = *context.execution;
        enqueueGrid(queries, targets, codes, offsets, sums, grid, ratio, workspace, result,
                    cuda::NativeAccess::stream(execution));
        execution.synchronize();
    }
}
