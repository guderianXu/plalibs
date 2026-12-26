#include <limits>
#include <stdexcept>

#include "nearest_xy.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::v1
{
    std::tuple<Tensor, Tensor> nearest_xy(const Tensor& queries, const Tensor& targets, Index k)
    {
        if (queries.dim() != 2 || targets.dim() != 2 || queries.size(1) != 2 || targets.size(1) != 2 ||
            queries.dtype() != kFloat32 || targets.dtype() != kFloat32 || queries.device() != targets.device() ||
            (!queries.is_cpu() && !queries.is_cuda()) || k < 1 || k > internal::distance::XY_CAPACITY ||
            k > targets.size(0))
            throw std::invalid_argument("expected Float32 XY rows on one CPU/CUDA device and 1..10 neighbors");
        if (targets.size(0) > std::numeric_limits<int>::max())
            throw std::overflow_error("nearest_xy exceeds Int32 target capacity");

        const Index rows = queries.size(0);
        auto distances = internal::tensor::emptyForWrite({rows, k}, queries.options());
        auto indices = internal::tensor::emptyForWrite({rows, k}, queries.options().dtype(kInt64));
        if (rows)
        {
            const auto q = queries.contiguous(), t = targets.contiguous();
#ifdef PLAMATRIX_WITH_CUDA
            if (q.is_cuda())
                internal::distance::nearestXYCuda(q, t, int(k), distances, indices);
            else
#endif
            {
                const auto* xy = q.data_ptr<float>();
                const auto* reference = t.data_ptr<float>();
                auto* d = distances.data_ptr<float>();
                auto* ids = indices.data_ptr<Index>();
                for (Index row = 0; row < rows; ++row)
                    internal::distance::nearestRow(xy + 2 * row, reference, int(t.size(0)), int(k),
                                                   d + k * row, ids + k * row);
            }
        }
        return {std::move(distances), std::move(indices)};
    }
}
