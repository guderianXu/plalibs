#include <algorithm>
#include <limits>

#include <cub/device/device_merge_sort.cuh>

#include "hct_matching.h"
#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::matching
{
    namespace
    {
        constexpr int THREADS = 256;

        unsigned blocks(Index n)
        {
            return unsigned(std::min<Index>(65535, (n - 1) / THREADS + 1));
        }

        __global__ void countChoices(Direction dir, int* order, int* counts, int* error)
        {
            for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < dir.queries;
                 i += Index(blockDim.x) * gridDim.x)
            {
                const int j = dir.choice(i);
                order[dir.offset + i] = j;
                if (j >= 0) atomicAdd(counts + dir.count_offset + j, 1);
                if (j == -2) atomicExch(error, 1);
            }
        }

        __global__ void choose(Direction dir, int* order, const int* counts, Candidate* items)
        {
            for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < dir.queries;
                 i += Index(blockDim.x) * gridDim.x)
            {
                const int row = dir.offset + int(i);
                const int j = order[row];
                const bool pass = j >= 0 && counts[dir.count_offset + j] == 1;
                if (pass) items[row] = dir.make(i, j);
                order[row] = pass ? row : -1;
            }
        }

        // An invalid suffix replaces a host count read between the two sorts.
        __global__ void uniquePairs(const Candidate* items, const int* order, int n, int* unique, int* directional)
        {
            for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
            {
                const int row = order[i];
                const bool first = row >= 0 && (!i || !sameDetector(items[row], items[order[i - 1]]));
                unique[i] = first ? row : -1;
                if (row >= 0 && (i + 1 == n || order[i + 1] < 0)) *directional = int(i + 1);
            }
        }

        __global__ void emit(const Candidate* items, const int* order, int n, Index* pairs, float* quality, int* kept)
        {
            for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
            {
                const int row = order[i];
                if (row < 0) continue;
                write(items[row], pairs + 4*i, quality + 2*i);
                if (i + 1 == n || order[i + 1] < 0) *kept = int(i + 1);
            }
        }

        __global__ void localKernel(Neighborhood a, Neighborhood b, int k, Index n, bool* keep)
        {
            for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
                keep[i] = common(a, b, k * i, k);
        }
    }

    Index candidatesCuda(const std::vector<Direction>& directions, HctMatches& out)
    {
        cuda::DeviceGuard guard(out.pairs.device().index());
        auto& context = *tensor::Access::storage(out.pairs).context;
        auto lock = context.acquire();
        auto& execution = *context.execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        const auto options = out.pairs.options();
        const int n = int(out.pairs.size(0));
        static_assert(alignof(Candidate) <= alignof(Index) && sizeof(Candidate) % sizeof(Index) == 0);
        auto storage = tensor::emptyForWrite({n, Index(sizeof(Candidate) / sizeof(Index))}, options);
        auto buffer = tensor::emptyForWrite({Index(n) * 2 + 3}, options.dtype(kInt32));
        auto* items = reinterpret_cast<Candidate*>(storage.data_ptr<Index>());
        auto* order = buffer.data_ptr<int>();
        auto* counts = order + n;
        auto* stats = counts + n;
        std::size_t bytes = 0;
        PLAMATRIX_CHECK_CUDA(cub::DeviceMergeSort::SortKeys(nullptr, bytes, order, n, Less{items, false}, stream));
        if (bytes > std::size_t(std::numeric_limits<Index>::max()))
            throw std::overflow_error("HCT sort workspace too large");
        auto scratch = tensor::emptyForWrite({std::max<Index>(1, Index(bytes))}, options.dtype(kUInt8));
        auto* temp = scratch.data_ptr<std::uint8_t>();
        int host[3]{};
        try
        {
            PLAMATRIX_CHECK_CUDA(cudaMemsetAsync(counts, 0, (Index(n) + 3) * sizeof(int), stream));
            for (const auto& dir : directions)
            {
                countChoices<<<blocks(dir.queries), THREADS, 0, stream>>>(dir, order, counts, stats);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                choose<<<blocks(dir.queries), THREADS, 0, stream>>>(dir, order, counts, items);
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            }
            PLAMATRIX_CHECK_CUDA(cub::DeviceMergeSort::SortKeys(temp, bytes, order, n, Less{items, false}, stream));
            // Counts are dead. Reuse their storage for the source permutation.
            uniquePairs<<<blocks(n), THREADS, 0, stream>>>(items, order, n, counts, stats + 1);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            PLAMATRIX_CHECK_CUDA(cub::DeviceMergeSort::SortKeys(temp, bytes, counts, n, Less{items, true}, stream));
            emit<<<blocks(n), THREADS, 0, stream>>>(items, counts, n, out.pairs.data_ptr<Index>(),
                                                    out.quality.data_ptr<float>(), stats + 2);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            PLAMATRIX_CHECK_CUDA(cudaMemcpyAsync(host, stats, sizeof(host), cudaMemcpyDeviceToHost, stream));
            execution.synchronize();
        }
        catch (...)
        {
            try { execution.synchronize(); } catch (...) {}
            throw;
        }
        if (host[0]) throw std::invalid_argument("invalid HCT row or distance");
        out.directional_count = host[1];
        return host[2];
    }

    void localCuda(Neighborhood a, Neighborhood b, int k, Tensor& keep)
    {
        cuda::DeviceGuard guard(keep.device().index());
        auto& context = *tensor::Access::storage(keep).context;
        auto lock = context.acquire();
        auto& execution = *context.execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        localKernel<<<blocks(keep.numel()), THREADS, 0, stream>>>(a, b, k, keep.numel(), keep.data_ptr<bool>());
        PLAMATRIX_CHECK_CUDA(cudaGetLastError());
        execution.synchronize();
    }
}
