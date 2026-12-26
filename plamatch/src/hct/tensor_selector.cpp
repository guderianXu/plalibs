#include <algorithm>
#include <cmath>
#include <limits>

#if __has_include(<plamatrix/tensor/ops/hct_selection.h>)
#include <plamatrix/tensor/ops/hct_selection.h>
#define PLAMATCH_HAS_HCT_SELECTION
#endif

#include "../compute/tensor_features.h"

namespace plamatch::tensor_detail
{
    pm::Tensor selectSpatial(const pm::Tensor& points,
                             std::size_t limit,
                             std::size_t width,
                             std::size_t height,
                             float source_scale,
                             bool oriented,
                             const ExecutionOptions& execution)
    {
        const auto count = points.size(0);
        if (limit == 0 || static_cast<std::size_t>(count) <= limit)
            return indices(count, points);
#ifdef PLAMATCH_HAS_HCT_SELECTION
        if (points.is_cuda() && points.dtype() == pm::kFloat32 && count <= std::numeric_limits<int>::max())
        {
            detail::checkCancelled(execution);
            auto selected = pm::hct_spatial_indices(points, static_cast<pm::Index>(limit),
                                                     static_cast<pm::Index>(width), static_cast<pm::Index>(height),
                                                     source_scale, oriented);
            detail::checkCancelled(execution);
            return selected;
        }
#endif
        const auto side = static_cast<pm::Index>(std::max(1.0, std::floor(std::sqrt(double(limit) * 0.125))));
        const auto factor = sourceFactor(points, source_scale);
        const auto x = (column(points, X) - 0.5) * factor + 0.5, y = (column(points, Y) - 0.5) * factor + 0.5;
        const auto cx = (x * side / static_cast<double>(width)).to(pm::kInt64);
        const auto cy = (y * side / static_cast<double>(height)).to(pm::kInt64);
        const auto valid = cx.ge(0).logical_and(cx.lt(side)).logical_and(cy.ge(0)).logical_and(cy.lt(side));
        const auto valid_rows = compact(valid);
        if (valid_rows.numel() < count)
        {
            return valid_rows.index_select(
                0,
                selectSpatial(
                    points.index_select(0, valid_rows), limit, width, height, source_scale, oriented, execution));
        }
        const auto cells = (cy * side + cx).clamp(0, side * side - 1);
        auto counts = pm::zeros({side * side}, cells.options());
        counts.scatter_add_(0, cells, valid.to(pm::kInt64));
        auto low = pm::zeros({}, cells.options()),
             high = pm::full({}, static_cast<pm::Index>(limit + 1), cells.options());
        for (std::size_t iterations = limit + 1; iterations > 0; iterations >>= 1)
        {
            const auto middle = (low + high).bitwise_right_shift(1);
            const auto assigned = pm::where(counts.lt(middle), counts, middle).sum();
            const auto fits = assigned.le(static_cast<pm::Index>(limit));
            low = pm::where(fits, middle, low);
            high = pm::where(fits, high, middle);
        }
        auto quotas = pm::where(counts.lt(low), counts, low);
        const auto remaining = static_cast<pm::Index>(limit) - quotas.sum();
        const auto available = counts.gt(low);
        quotas = quotas + available.logical_and(prefixSum(available.to(pm::kInt64)).le(remaining)).to(pm::kInt64);
        std::vector<pm::Tensor> keys{cells,
                                     -column(points, Response),
                                     -(column(points, Scale) * factor),
                                     -column(points, Polarity).gt(0).to(pm::kInt64),
                                     -column(points, Octave),
                                     -column(points, Level),
                                     -column(points, Y),
                                     -column(points, X)};
        if (oriented)
            keys.push_back(-column(points, Angle));
        const auto order = stableOrder(keys, execution), sorted_cells = cells.index_select(0, order);
        const auto positions = indices(count, points);
        const auto previous = pm::cat({pm::full({1}, -1, cells.options()), sorted_cells.narrow(0, 0, count - 1)}, 0);
        const auto start = prefixMax(pm::where(sorted_cells.ne(previous), positions, 0));
        const auto keep =
            (positions - start).lt(quotas.index_select(0, sorted_cells)).logical_and(valid.index_select(0, order));
        auto selected = order.masked_select(keep);
        return selected.index_select(0, stableOrder({selected}, execution));
    }
} // namespace plamatch::tensor_detail
