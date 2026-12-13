#include <algorithm>
#include <cmath>
#include <numbers>

#include "tensor_features.h"
#include "tensor_constants.h"

namespace plamatch::tensor_detail
{
    DeviceFeatures orient(const pm::Tensor& image,
                          const DeviceFeatures& candidates,
                          bool hct,
                          const ExecutionOptions& execution,
                          int support_radius)
    {
        const auto count = candidates.points.size(0);
        if (count == 0)
            return candidates;
        // HCT callers may tighten the 20-pixel cap using the accepted scale
        // offset bound (abs(os)<=1). Omitting exterior zero votes preserves the
        // row-major order of every retained histogram contribution.
        const auto max_radius = hct ? std::min<pm::Index>(20, support_radius)
                                    : std::min<pm::Index>(support_radius, std::max(image.size(0), image.size(1)));
        const auto side = 2 * max_radius + 1, samples = side * side;
        const auto constants =
            TensorConstants::get("orientation-" + std::to_string(max_radius),
                                 image.device(),
                                 [&]
                                 {
                                     const auto grid = pm::arange(-max_radius, max_radius + 1, 1, image.options());
                                     const auto zero = pm::zeros({side, side}, image.options());
                                     return std::vector<pm::Tensor>{(grid.view({1, side}) + zero).view({1, samples}),
                                                                    (grid.view({side, 1}) + zero).view({1, samples}),
                                                                    (indices(36, image) + 35).remainder(36),
                                                                    (indices(36, image) + 1).remainder(36)};
                                 });
        const auto dx = constants[0], dy = constants[1], left_index = constants[2], right_index = constants[3];
        std::vector<pm::Tensor> point_batches, identity_batches;
        const auto budget = image.is_cuda() ? 524288 : 131072;
        const auto batch = std::max<pm::Index>(1, std::min<pm::Index>(128, budget / samples));
        for (pm::Index begin = 0; begin < count; begin += batch)
        {
            detail::checkCancelled(execution);
            const auto size = std::min(batch, count - begin);
            const auto points = candidates.points.narrow(0, begin, size);
            const auto sigma = column(points, Scale).view({size, 1}) * 1.5;
            const auto radius = hct ? (sigma * 3 + 0.5).floor().clamp(0, 20) : roundAway(sigma * 3);
            const auto cx = (hct ? column(points, X).floor() : roundAway(column(points, X))).view({size, 1});
            const auto cy = (hct ? column(points, Y).floor() : roundAway(column(points, Y))).view({size, 1});
            const auto px = cx + dx, py = cy + dy;
            auto valid = dx.abs()
                             .le(radius)
                             .logical_and(dy.abs().le(radius))
                             .logical_and(px.ge(1))
                             .logical_and(py.ge(1))
                             .logical_and(px.lt(image.size(1) - 1))
                             .logical_and(py.lt(image.size(0) - 1));
            if (hct)
            {
                valid = valid.logical_and((dx * dx + dy * dy).le(radius * radius))
                            .logical_and(cx.gt(radius))
                            .logical_and(cy.gt(radius))
                            .logical_and((cx + radius + 1).lt(image.size(1)))
                            .logical_and((cy + radius + 1).lt(image.size(0)));
            }
            const auto [gx, down] = sampleGradient(image, px, py);
            const auto gy = hct ? -down : down;
            const auto magnitude = (gx * gx + gy * gy).sqrt();
            const auto angle = pm::atan2(gy, gx) + (hct ? double(3.1415927410125732F) : std::numbers::pi);
            const auto bin =
                (hct ? (angle * double(5.729578F) + 0.5).floor() : roundAway(angle * (36 / (2 * std::numbers::pi))))
                    .to(pm::kInt64)
                    .remainder(36);
            const auto inverse = 1 / (sigma * (sigma + sigma));
            const auto weight = hct ? (-(dx * dx) * inverse).exp() * (-(dy * dy) * inverse).exp()
                                    : (-(dx * dx + dy * dy) * inverse).exp();
            auto histogram = pm::zeros({size, 36}, image.options());
            histogram.scatter_add_(1, bin, pm::where(valid, weight * magnitude, 0));
            for (int pass = 0; pass < (hct ? 2 : 6); ++pass)
            {
                const auto left = histogram.index_select(1, left_index), right = histogram.index_select(1, right_index);
                histogram = hct ? left * 0.25 + histogram * 0.5 + right * 0.25 : (left + histogram + right) / 3;
            }
            const auto left = histogram.index_select(1, left_index), right = histogram.index_select(1, right_index);
            const auto [maximum, unused] = histogram.max(1, true);
            auto peak = histogram.gt(left)
                            .logical_and(histogram.gt(right))
                            .logical_and(histogram.ge(maximum * 0.8))
                            .logical_and(histogram.gt(0));
            if (hct)
            {
                peak = peak.logical_and(prefixSum(peak.to(pm::kInt64).transpose(0, 1)).transpose(0, 1).le(10));
            }
            const auto locations = peak.nonzero();
            if (locations.size(0) == 0)
                continue;
            const auto bins = locations.select(1, 1).clone(), rows = locations.select(1, 0).clone();
            auto refined = indices(36, image).to(pm::kFloat32).view({1, 36}) +
                           (left - right) * 0.5 / (left + right - histogram * 2);
            if (hct)
                refined = refined.remainder(36);
            const auto angles = refined * (hct ? double(0.17453292F) : 2 * std::numbers::pi / 36) -
                                (hct ? double(3.1415927410125732F) : std::numbers::pi);
            auto expanded = points.index_select(0, rows).clone();
            expanded.select(1, Angle).copy_(angles.view({size * 36}).index_select(0, rows * 36 + bins));
            expanded.select(1, Bin).copy_(bins.to(pm::kFloat32));
            point_batches.push_back(expanded);
            identity_batches.push_back(candidates.detector.narrow(0, begin, size).index_select(0, rows));
        }
        if (point_batches.empty())
        {
            return {pm::empty({0, Columns}, image.options()), pm::empty({0}, image.options().dtype(pm::kInt64)), {}};
        }
        return {pm::cat(point_batches, 0), pm::cat(identity_batches, 0), {}};
    }
} // namespace plamatch::tensor_detail
