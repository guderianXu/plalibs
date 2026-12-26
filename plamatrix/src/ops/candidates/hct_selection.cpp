#include <algorithm>
#include <limits>
#include <numeric>

#include "hct_selection.h"
#include "plamatrix/internal/tensor/storage.h"
#include "plamatrix/tensor/ops/indexing.h"

namespace plamatrix::v1
{
    namespace
    {
        using namespace internal::candidates;

        void selectSpatialCpu(const Tensor& points, SpatialGrid grid, int limit, bool oriented, Tensor& keep)
        {
            const auto* data = points.data_ptr<float>();
            const int n = static_cast<int>(points.size(0));
            std::vector<int> cells(n), order(n), counts(grid.cells());
            std::iota(order.begin(), order.end(), 0);
            for (int i = 0; i < n; ++i)
            {
                cells[i] = grid.cell(data + Index(i) * 9);
                if (cells[i] < grid.cells()) ++counts[cells[i]];
            }
            std::sort(order.begin(), order.end(), SpatialLess{data, cells.data(), grid, oriented});
            // The largest common cap that fits, then one extra per eligible cell in raster order.
            int low = 0, high = limit + 1;
            while (low + 1 < high)
            {
                const int mid = low + (high - low) / 2;
                int assigned = 0;
                for (int count : counts) assigned += std::min(count, mid);
                if (assigned <= limit) low = mid;
                else high = mid;
            }
            int remaining = limit;
            for (int count : counts) remaining -= std::min(count, low);
            auto* mask = keep.data_ptr<bool>();
            std::fill_n(mask, n, false);
            int start = 0;
            for (int count : counts)
            {
                const int extra = count > low && remaining > 0;
                remaining -= extra;
                const int quota = std::min(count, low) + extra;
                for (int k = 0; k < quota; ++k) mask[order[start + k]] = true;
                start += count;
            }
        }
    }

    Tensor hct_spatial_indices(const Tensor& points, Index limit, Index width, Index height, float source_scale,
                               bool oriented)
    {
        if (points.dim() != 2 || points.size(1) != 9 || points.dtype() != kFloat32 ||
            (!points.is_cpu() && !points.is_cuda()) || limit < 0 || width <= 0 || height <= 0 ||
            !(source_scale > 0 && std::isfinite(source_scale * 32)))
            throw std::invalid_argument("expected Float32 [N,9] HCT points, nonnegative limit and positive extents");
        const Index count = points.size(0);
        if (!limit || count <= limit) return arange(count, points.options().dtype(kInt64));
        if (count > std::numeric_limits<int>::max())
            throw std::overflow_error("HCT spatial selection exceeds Int32 row capacity");
        const int side = std::max(1, static_cast<int>(std::sqrt(double(limit) * 0.125)));
        const SpatialGrid grid{side, float(width), float(height), source_scale};
        const auto input = points.contiguous();
        auto keep = internal::tensor::emptyForWrite({count}, points.options().dtype(kBool));
#ifdef PLAMATRIX_WITH_CUDA
        if (input.is_cuda()) selectSpatialCuda(input, grid, static_cast<int>(limit), oriented, keep);
        else
#endif
            selectSpatialCpu(input, grid, static_cast<int>(limit), oriented, keep);
        // Compact in original row order, avoiding a second permutation sort.
        const auto selected = keep.nonzero();
        return selected.view({selected.numel()});
    }
}
