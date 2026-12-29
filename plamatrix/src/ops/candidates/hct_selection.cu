#include <algorithm>
#include <limits>

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_merge_sort.cuh>

#include "hct_selection.h"
#include "plamatrix/internal/cuda/device_guard.h"
#include "plamatrix/internal/cuda/native.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::candidates
{
    namespace
    {
        constexpr int THREADS = 256;

        __global__ void classify(const float* points, Index n, SpatialGrid grid, int* cells, int* counts, int* order)
        {
            for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
            {
                const int cell = grid.cell(points + 9 * i);
                order[i] = int(i);
                cells[i] = cell;
                if (cell < grid.cells()) atomicAdd(counts + cell, 1);
            }
        }

        // The number of cells is about limit/8. Keep the cap search on one block
        // instead of synchronizing a sequence of scalar comparisons with the host.
        __global__ void quotas(int* counts, int cells, int limit, int* response_ends, float response_fraction)
        {
            using Reduce = cub::BlockReduce<int, THREADS>;
            using Scan = cub::BlockScan<int, THREADS>;
            __shared__ typename Reduce::TempStorage reduce;
            __shared__ typename Scan::TempStorage scan;
            __shared__ int total;
            const int lane = threadIdx.x;
            int low = 0, high = limit + 1, remaining = limit;
            while (low + 1 < high)
            {
                const int mid = low + (high - low) / 2;
                int local = 0;
                for (int i = lane; i < cells; i += THREADS) local += min(counts[i], mid);
                const int sum = Reduce(reduce).Sum(local);
                if (lane == 0) total = sum;
                __syncthreads();
                if (total <= limit)
                {
                    low = mid;
                    remaining = limit - total;
                }
                else high = mid;
                __syncthreads();
            }

            // Replace each count with the exclusive end of the kept part of
            // that cell's sorted run. Both prefixes carry across block-sized chunks.
            int start = 0, eligible = 0;
            for (int base = 0; base < cells; base += THREADS)
            {
                const int cell = base + lane;
                const int n = cell < cells ? counts[cell] : 0;
                int offset, row_sum, rank, eligible_sum;
                Scan(scan).ExclusiveSum(n, offset, row_sum);
                __syncthreads();
                Scan(scan).ExclusiveSum(int(n > low), rank, eligible_sum);
                __syncthreads();
                const int extra = n > low && eligible + rank < remaining;
                if (cell < cells)
                {
                    const int quota = min(n, low) + extra;
                    counts[cell] = start + offset + quota;
                    if (response_ends)
                    {
                        const Index share = Index(float(quota) * response_fraction);
                        response_ends[cell] = start + offset + (share < quota ? int(share) : quota);
                    }
                }
                start += row_sum;
                eligible += eligible_sum;
            }
        }

        __global__ void mark(Index n, const int* order, const int* cells, const int* ends, int invalid, bool* keep)
        {
            for (Index i = Index(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += Index(blockDim.x) * gridDim.x)
            {
                const int row = order[i], cell = cells[row];
                keep[row] = cell < invalid && i < ends[cell];
            }
        }
    }

    void selectSpatialCuda(const Tensor& points, SpatialGrid grid, int limit, bool oriented,
                           float response_fraction, Tensor& keep)
    {
        cuda::DeviceGuard guard(points.device().index());
        auto& context = *tensor::Access::storage(points).context;
        auto lock = context.acquire();
        auto& execution = *context.execution;
        const auto stream = cuda::NativeAccess::stream(execution);
        const auto options = points.options().dtype(kInt32);
        const int n = static_cast<int>(points.size(0));
        const bool mixed = response_fraction < 1.f;
        auto buffers = tensor::emptyForWrite({Index(n) * 2 + grid.cells() * (mixed ? 2 : 1)}, options);
        auto* order = buffers.data_ptr<int>();
        auto* cells = order + n;
        auto* counts = cells + n;
        auto* response_ends = mixed ? counts + grid.cells() : nullptr;
        const SpatialLess less{points.data_ptr<float>(), cells, grid, oriented};
        std::size_t bytes = 0;
        PLAMATRIX_CHECK_CUDA(cub::DeviceMergeSort::SortKeys(nullptr, bytes, order, n, less, stream));
        if (bytes > std::size_t(std::numeric_limits<Index>::max()))
            throw std::overflow_error("spatial sort workspace too large");
        auto workspace = tensor::emptyForWrite({std::max<Index>(1, Index(bytes))}, options.dtype(kUInt8));
        const unsigned blocks = unsigned(std::min(65535, (n - 1) / THREADS + 1));
        try
        {
            PLAMATRIX_CHECK_CUDA(cudaMemsetAsync(counts, 0, grid.cells() * sizeof(int), stream));
            classify<<<blocks, THREADS, 0, stream>>>(less.points, n, grid, cells, counts, order);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            quotas<<<1, THREADS, 0, stream>>>(counts, grid.cells(), limit, response_ends, response_fraction);
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            PLAMATRIX_CHECK_CUDA(cub::DeviceMergeSort::SortKeys(workspace.data_ptr<std::uint8_t>(), bytes,
                                                                order, n, less, stream));
            if (mixed)
            {
                mark<<<blocks, THREADS, 0, stream>>>(n, order, cells, response_ends, grid.cells(), keep.data_ptr<bool>());
                PLAMATRIX_CHECK_CUDA(cudaGetLastError());
                auto by_scale = less;
                by_scale.winners = keep.data_ptr<bool>();
                PLAMATRIX_CHECK_CUDA(cub::DeviceMergeSort::SortKeys(workspace.data_ptr<std::uint8_t>(), bytes,
                                                                    order, n, by_scale, stream));
            }
            mark<<<blocks, THREADS, 0, stream>>>(n, order, cells, counts, grid.cells(), keep.data_ptr<bool>());
            PLAMATRIX_CHECK_CUDA(cudaGetLastError());
            execution.synchronize();
        }
        catch (...)
        {
            // The scratch Tensor must outlive all work already queued on the context stream.
            try { execution.synchronize(); } catch (...) {}
            throw;
        }
    }
}
