#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "hct_guided.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::v1
{
    namespace
    {
        void checkGrid(const Tensor& queries, const Tensor& targets, const Tensor& codes, const Tensor& offsets,
                       const Tensor& sums, const HctGuidedGrid& grid, float ratio)
        {
            const Index area = Index(grid.target_rows) * grid.target_columns;
            if (grid.source_columns <= 0 || grid.source_step <= 0 || grid.target_columns <= 0 ||
                grid.target_rows <= 0 || grid.target_step <= 0 || area > 10'000'000 ||
                !(grid.width > 0 && grid.height > 0) || !std::isfinite(grid.width) || !std::isfinite(grid.height) ||
                !(ratio > 0 && ratio < 1) || (!queries.is_cpu() && !queries.is_cuda()) ||
                targets.device() != queries.device() || offsets.device() != queries.device() ||
                sums.device() != queries.device() || codes.device() != queries.device() ||
                queries.dtype() != kUInt8 || targets.dtype() != kUInt8 || queries.dim() != 2 || targets.dim() != 2 ||
                queries.size(1) != 64 || targets.size(1) != 64 || codes.dtype() != kInt32 || codes.dim() != 1 ||
                codes.numel() != queries.size(0) || offsets.dtype() != kInt32 || offsets.dim() != 1 ||
                offsets.numel() != 2 * area + 1 || sums.dtype() != kFloat32 || sums.dim() != 2 || sums.size(1) != 4 ||
                sums.size(0) == 0 || sums.size(0) > 10'000'000 || sums.size(0) % grid.source_columns)
                throw std::invalid_argument("invalid guided HCT grid, descriptors, offsets, seed sums or ratio");
            if (targets.size(0) > std::numeric_limits<int>::max())
                throw std::overflow_error("guided HCT target indices exceed Int32 capacity");
        }
    }

    Tensor hct_guided_grid_pair(const HctGuidedSide& first, const HctGuidedSide& second, float ratio)
    {
        const auto check = [ratio](const HctGuidedSide& a, const HctGuidedSide& b)
        {
            checkGrid(a.descriptors, b.descriptors, a.codes, b.offsets, a.sums, a.grid, ratio);
        };
        check(first, second);
        check(second, first);
        const Index n = first.descriptors.size(0), m = second.descriptors.size(0);
        auto result = internal::tensor::emptyForWrite({n + m, 3}, first.codes.options());
        if (!n && !m) return result;
#ifdef PLAMATRIX_WITH_CUDA
        if (first.descriptors.is_cuda())
        {
            const auto pack = [](const HctGuidedSide& side)
            {
                return HctGuidedSide{side.descriptors.contiguous(), side.codes.contiguous(), side.offsets.contiguous(),
                                     side.sums.contiguous(), side.grid};
            };
            internal::matching::guidedPairCuda(pack(first), pack(second), ratio, result);
            return result;
        }
#endif
        const auto run = [ratio](const HctGuidedSide& a, const HctGuidedSide& b)
        {
            return hct_guided_grid_search(a.descriptors, b.descriptors, a.codes, b.offsets, a.sums, a.grid, ratio);
        };
        if (n) result.narrow(0, 0, n).copy_(run(first, second));
        if (m) result.narrow(0, n, m).copy_(run(second, first));
        return result;
    }

    Tensor hct_guided_grid_search(const Tensor& queries, const Tensor& targets, const Tensor& codes,
                                  const Tensor& offsets, const Tensor& sums, const HctGuidedGrid& grid, float ratio)
    {
        checkGrid(queries, targets, codes, offsets, sums, grid, ratio);
        const auto n = queries.size(0);
        if (!n) return internal::tensor::emptyForWrite({0, 3}, codes.options());
        const auto ids = codes.contiguous(), starts = offsets.contiguous(), input = sums.contiguous();
#ifdef PLAMATRIX_WITH_CUDA
        if (queries.is_cuda())
        {
            auto result = internal::tensor::emptyForWrite({n, 3}, codes.options());
            internal::matching::guidedGridCuda(queries.contiguous(), targets.contiguous(), ids, starts, input,
                                               grid, ratio, result);
            return result;
        }
#endif
        const int cells = static_cast<int>(sums.size(0));
        std::vector<int> windows(12 * cells);
        for (int i = 0; i < cells; ++i)
            internal::matching::guidedWindows(grid, input.data_ptr<float>(), cells, starts.data_ptr<int>(), i,
                                              windows.data() + 12 * i);
        auto ranges = internal::tensor::emptyForWrite({n, 6}, codes.options());
        auto* out = ranges.data_ptr<int>();
        for (Index i = 0; i < n; ++i)
        {
            const int code = ids.data_ptr<int>()[i];
            if (code >= 0 && code < 2 * cells)
                std::copy_n(windows.data() + 6 * code, 6, out + 6 * i);
            else
                std::fill_n(out + 6 * i, 6, 0);
        }
        return hct_guided_search(queries, targets, ranges, ratio);
    }

    Tensor hct_guided_search(const Tensor& queries, const Tensor& targets, const Tensor& ranges, float ratio)
    {
        if (!(ratio > 0 && ratio < 1) || (!queries.is_cpu() && !queries.is_cuda()) ||
            queries.device() != targets.device() || queries.device() != ranges.device() ||
            queries.dtype() != kUInt8 || targets.dtype() != kUInt8 || ranges.dtype() != kInt32 ||
            queries.dim() != 2 || targets.dim() != 2 || ranges.dim() != 2 ||
            queries.size(1) != 64 || targets.size(1) != 64 || ranges.size(1) != 6 ||
            queries.size(0) != ranges.size(0))
            throw std::invalid_argument("expected same-device UInt8 [N,64], [M,64], Int32 [N,6] and ratio in (0,1)");
        if (targets.size(0) > std::numeric_limits<int>::max())
            throw std::overflow_error("guided HCT target indices exceed Int32 capacity");
        auto result = internal::tensor::emptyForWrite({queries.size(0), 3}, ranges.options());
        if (!queries.size(0)) return result;
        const auto q = queries.contiguous(), t = targets.contiguous(), r = ranges.contiguous();
#ifdef PLAMATRIX_WITH_CUDA
        if (queries.is_cuda())
        {
            internal::matching::guidedCuda(q, t, r, ratio, result);
            return result;
        }
#endif
        const auto* a = q.data_ptr<std::uint8_t>();
        const auto* b = t.numel() ? t.data_ptr<std::uint8_t>() : nullptr;
        const auto* spans = r.data_ptr<int>();
        auto* out = result.data_ptr<int>();
        const int size = static_cast<int>(t.size(0));
        const Index count = q.size(0);
        #pragma omp parallel for schedule(static) if(count >= 128)
        for (Index i = 0; i < count; ++i)
        {
            const auto* row = spans + 6 * i;
            internal::matching::GuidedBest best;
            if (internal::matching::validRanges(row, size))
            {
                for (int k = 0; k < 6; k += 2)
                    for (Index j = row[k]; j < row[k + 1]; ++j)
                    {
                        int distance = 0;
                        for (int p = 0; p < 64; ++p)
                        {
                            unsigned v = a[64 * i + p] ^ b[64 * j + p];
                            v -= (v >> 1) & 0x55u;
                            v = (v & 0x33u) + ((v >> 2) & 0x33u);
                            distance += (v + (v >> 4)) & 0x0fu;
                        }
                        best.consider(static_cast<int>(j), distance);
                    }
            }
            best.write(out + 3 * i, ratio);
        }
        return result;
    }
}
