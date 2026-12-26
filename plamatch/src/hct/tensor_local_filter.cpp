#include <algorithm>
#include <bit>
#include <cstdint>

#if __has_include(<plamatrix/tensor/ops/nearest_xy.h>)
#include <plamatrix/tensor/ops/nearest_xy.h>
#define PLAMATCH_HAS_NEAREST_XY
#endif

#if __has_include(<plamatrix/tensor/ops/hct_matching.h>)
#include <plamatrix/tensor/ops/hct_matching.h>
#define PLAMATCH_HAS_HCT_MATCHING
#endif

#include "../compute/tensor_features.h"

namespace plamatch::tensor_detail
{
    pm::Tensor upperMedianDistance(const pm::Tensor& values, const ExecutionOptions& execution)
    {
        if (values.dtype() != pm::kFloat32 || values.dim() != 1 || values.numel() == 0)
            throw std::invalid_argument("Distance median requires a nonempty Float32 vector");
        const auto rank = values.numel() / 2;
#if defined(PLAMATRIX_TENSOR_ORDERING_API)
        if (values.is_cpu() || values.is_cuda())
        {
            detail::checkCancelled(execution);
            if (values.is_cuda() && values.numel() >= 512 &&
                values.ge(0).to(pm::kInt64).sum().item<pm::Index>() != values.numel())
                throw std::invalid_argument("Distance median requires nonnegative values without NaNs");
            // HCT needs the upper middle on even-length rows, unlike median().
            return std::get<0>(pm::kthvalue(values, rank + 1, 0));
        }
#endif
        if (!values.is_cuda() || values.numel() < 512)
        {
            const auto [lower, unused] = values.topk(rank + 1, 0, false, true);
            return lower.select(0, rank);
        }
        if (values.ge(0).to(pm::kInt64).sum().item<pm::Index>() != values.numel())
            throw std::invalid_argument("Distance median requires nonnegative values without NaNs");
        // Nonnegative IEEE Float32 bit patterns are ordered, including +infinity.
        // Find the first representable threshold containing rank+1 elements.
        // At most 31 device count reductions replace topk(N/2)'s large output
        // and repeated scans. Only scalar counts cross the device boundary.
        std::uint32_t low = 0, high = 0x7f800000U;
        while (low < high)
        {
            detail::checkCancelled(execution);
            const auto middle = low + (high - low) / 2;
            const auto threshold = std::bit_cast<float>(middle);
            const auto count = values.le(double(threshold)).to(pm::kInt64).sum().item<pm::Index>();
            if (count > rank)
                high = middle;
            else
                low = middle + 1;
        }
        return pm::full({}, double(std::bit_cast<float>(low)), values.options());
    }

    namespace
    {
        DeviceNearest neighbors(const pm::Tensor& xy, const ExecutionOptions& execution)
        {
            const auto count = xy.size(0), k = std::min<pm::Index>(10, count);
            std::vector<pm::Tensor> all_indices, all_distances;
#ifdef PLAMATCH_HAS_NEAREST_XY
            if (xy.is_cuda() && xy.dtype() == pm::kFloat32)
            {
                // Exact self-neighbors, including the point itself. Limit work between
                // cancellation checks without splitting the candidate list for a query.
                constexpr pm::Index comparisons = 16384 * 16384;
                const auto batch = std::max<pm::Index>(1, comparisons / count);
                for (pm::Index begin = 0; begin < count; begin += batch)
                {
                    detail::checkCancelled(execution);
                    const auto queries = xy.narrow(0, begin, std::min(batch, count - begin));
                    auto [values, indices] = pm::nearest_xy(queries, xy, k);
                    if (batch >= count) return {std::move(indices), std::move(values)};
                    all_indices.push_back(std::move(indices));
                    all_distances.push_back(std::move(values));
                }
                return {pm::cat(all_indices, 0), pm::cat(all_distances, 0)};
            }
#endif
            for (pm::Index qb = 0; qb < count; qb += 64)
            {
                const auto qn = std::min<pm::Index>(64, count - qb);
                const auto qx = xy.narrow(0, qb, qn).select(1, 0).view({qn, 1});
                const auto qy = xy.narrow(0, qb, qn).select(1, 1).view({qn, 1});
                pm::Tensor best, ids;
                for (pm::Index tb = 0; tb < count; tb += 512)
                {
                    detail::checkCancelled(execution);
                    const auto tn = std::min<pm::Index>(512, count - tb);
                    const auto dx = qx - xy.narrow(0, tb, tn).select(1, 0).view({1, tn});
                    const auto dy = qy - xy.narrow(0, tb, tn).select(1, 1).view({1, tn});
                    auto [distance, index] = (dx * dx + dy * dy).topk(std::min(k, tn), 1, false, true);
                    index = index + tb;
                    if (best.defined())
                    {
                        const auto merged = pm::cat({best, distance}, 1), merged_ids = pm::cat({ids, index}, 1);
                        auto [values, order] = merged.topk(std::min(k, merged.size(1)), 1, false, true);
                        ids = merged_ids.gather(1, order);
                        best = values;
                    }
                    else
                    {
                        best = distance;
                        ids = index;
                    }
                }
                all_indices.push_back(ids);
                all_distances.push_back(best);
            }
            return {pm::cat(all_indices, 0), pm::cat(all_distances, 0)};
        }

        pm::Tensor accepted(const DeviceNearest& nearest, std::size_t extent, const ExecutionOptions& execution)
        {
            const auto k = nearest.distances.size(1);
            const auto fifth = nearest.distances.select(1, 4);
            const auto local = upperMedianDistance(fifth, execution) * 4;
            const float radius = static_cast<float>(extent) * 0.050000001F;
            const auto threshold = pm::where(indices(k, nearest.indices).lt(5), local, double(radius * radius));
            return nearest.distances.le(threshold.view({1, k}));
        }
    } // namespace

    pm::Tensor localFilter(const pm::Tensor& first_xy,
                           const pm::Tensor& second_xy,
                           std::size_t first_extent,
                           std::size_t second_extent,
                           const ExecutionOptions& execution)
    {
        const auto count = first_xy.size(0);
        if (count <= 7)
            return indices(0, first_xy);
        const auto a = neighbors(first_xy, execution), b = neighbors(second_xy, execution);
#ifdef PLAMATCH_HAS_HCT_MATCHING
        if (first_xy.is_cuda() && first_xy.dtype() == pm::kFloat32)
        {
            detail::checkCancelled(execution);
            const auto squared = [](std::size_t extent)
            {
                const float radius = static_cast<float>(extent) * 0.050000001F;
                return radius * radius;
            };
            return compact(pm::hct_local_mask(a.distances, a.indices, b.distances, b.indices,
                                              squared(first_extent), squared(second_extent)));
        }
#endif
        const auto keep_a = accepted(a, first_extent, execution), keep_b = accepted(b, second_extent, execution);
        const auto k = a.indices.size(1);
        const auto intersections = a.indices.view({count, k, 1})
                                       .eq(b.indices.view({count, 1, k}))
                                       .logical_and(keep_b.view({count, 1, k}))
                                       .to(pm::kInt64)
                                       .sum(2)
                                       .gt(0)
                                       .logical_and(keep_a);
        return compact(intersections.to(pm::kInt64).sum(1).ge(3));
    }
} // namespace plamatch::tensor_detail
