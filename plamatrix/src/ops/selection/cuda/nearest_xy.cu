#include <algorithm>

#include "../nearest_xy.h"
#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::distance
{
    namespace
    {
        __global__ void nearestXYKernel(const float* queries, Index rows, const float* targets, int count,
                                        int k, float* distances, Index* indices)
        {
            for (Index row = Index(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
                 row += Index(blockDim.x) * gridDim.x)
                nearestRow(queries + 2 * row, targets, count, k, distances + k * row, indices + k * row);
        }
    }

    void nearestXYCuda(const Tensor& queries, const Tensor& targets, int k, Tensor& distances, Tensor& indices)
    {
        cuda::DeviceGuard guard(queries.device().index());
        auto& context = *tensor::Access::storage(queries).context;
        auto lock = context.acquire();
        auto& execution = *context.execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        const auto rows = queries.size(0);
        constexpr int threads = 128;
        const auto blocks = unsigned(std::min<Index>(65535, (rows - 1) / threads + 1));
        nearestXYKernel<<<blocks, threads, 0, stream>>>(queries.data_ptr<float>(), rows, targets.data_ptr<float>(),
                                                        int(targets.size(0)), k, distances.data_ptr<float>(),
                                                        indices.data_ptr<Index>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }
}
