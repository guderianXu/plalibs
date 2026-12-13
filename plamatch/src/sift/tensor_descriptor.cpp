#include <algorithm>
#include <numbers>

#include "../compute/tensor_features.h"
#include "../compute/tensor_constants.h"

namespace plamatch::tensor_detail
{
    pm::Tensor describeSift(
        const pm::Tensor& image, const pm::Tensor& points, int radius, bool root, const ExecutionOptions& execution)
    {
        const auto count = points.size(0);
        if (count == 0)
            return pm::empty({0, 128}, image.options());
        radius = static_cast<int>(std::min<pm::Index>(radius, std::max(image.size(0), image.size(1))));
        const pm::Index side = 2 * radius + 1, samples = side * side;
        const auto constants =
            TensorConstants::get("sift-descriptor-" + std::to_string(radius),
                                 image.device(),
                                 [&]
                                 {
                                     const auto grid = pm::arange(-radius, radius + 1, 1, image.options());
                                     const auto zero = pm::zeros({side, side}, image.options());
                                     const auto corners = indices(8, image).view({1, 1, 8});
                                     return std::vector<pm::Tensor>{(grid.view({1, side}) + zero).view({1, samples}),
                                                                    (grid.view({side, 1}) + zero).view({1, samples}),
                                                                    corners.bitwise_right_shift(1).bitwise_and(1),
                                                                    corners.bitwise_right_shift(2),
                                                                    corners.bitwise_and(1)};
                                 });
        const auto dx = constants[0], dy = constants[1], corner_x = constants[2], corner_y = constants[3],
                   corner_o = constants[4];
        // Target 524288 samples / 4194304 trilinear votes on CUDA. A support
        // larger than the budget is processed alone. More independent rows
        // improve GPU occupancy and amortize validation.
        const auto budget = image.is_cuda() ? 524288 : 131072;
        const auto batch = std::max<pm::Index>(1, std::min<pm::Index>(64, budget / samples));
        auto descriptors = pm::empty({count, 128}, image.options());
        for (pm::Index begin = 0; begin < count; begin += batch)
        {
            detail::checkCancelled(execution);
            const auto size = std::min(batch, count - begin);
            const auto rows = points.narrow(0, begin, size);
            const auto field = [&](Column c) { return column(rows, c).view({size, 1}); };
            const auto px = roundAway(field(X)) + dx, py = roundAway(field(Y)) + dy;
            const auto cell = field(Scale) * 3, angle = field(Angle), cosine = angle.cos(), sine = angle.sin();
            const auto rx = (cosine * (px - field(X)) + sine * (py - field(Y))) / cell;
            const auto ry = (-sine * (px - field(X)) + cosine * (py - field(Y))) / cell;
            const auto xb = rx + 1.5, yb = ry + 1.5;
            const auto support = roundAway(cell * (std::numbers::sqrt2 * 2.5));
            const auto valid = px.ge(1)
                                   .logical_and(py.ge(1))
                                   .logical_and(px.lt(image.size(1) - 1))
                                   .logical_and(py.lt(image.size(0) - 1))
                                   .logical_and(xb.gt(-1))
                                   .logical_and(xb.lt(4))
                                   .logical_and(yb.gt(-1))
                                   .logical_and(yb.lt(4))
                                   .logical_and(dx.abs().le(support))
                                   .logical_and(dy.abs().le(support));
            const auto [gx, gy] = sampleGradient(image, px, py);
            const auto magnitude = (gx * gx + gy * gy).sqrt() * (-(rx * rx + ry * ry) / 8).exp();
            auto ob = (pm::atan2(gy, gx) - angle) * (8 / (2 * std::numbers::pi));
            ob = ob - (ob / 8).floor() * 8;
            // Keep the original sample-major y/x/orientation vote order while
            // evaluating all eight trilinear corners in one broadcasted batch.
            const auto xi = xb.floor().view({size, samples, 1}), yi = yb.floor().view({size, samples, 1}),
                       oi = ob.floor().view({size, samples, 1});
            const auto fx = xb.view({size, samples, 1}) - xi, fy = yb.view({size, samples, 1}) - yi,
                       fo = ob.view({size, samples, 1}) - oi;
            const auto wx = pm::where(corner_x.eq(1), fx, 1 - fx);
            const auto wy = pm::where(corner_y.eq(1), fy, 1 - fy);
            const auto wo = pm::where(corner_o.eq(1), fo, 1 - fo);
            const auto cell_x = xi.to(pm::kInt64) + corner_x, cell_y = yi.to(pm::kInt64) + corner_y;
            const auto inside = valid.view({size, samples, 1})
                                    .logical_and(cell_y.ge(0))
                                    .logical_and(cell_y.lt(4))
                                    .logical_and(cell_x.ge(0))
                                    .logical_and(cell_x.lt(4));
            const auto address =
                ((cell_y * 4 + cell_x) * 8 + (oi.to(pm::kInt64) + corner_o).remainder(8)).clamp(0, 127);
            const auto votes = pm::where(inside, magnitude.view({size, samples, 1}) * wx * wy * wo, 0);
            auto histogram = pm::zeros({size, 128}, image.options());
            histogram.scatter_add_(1, address.view({size, samples * 8}), votes.view({size, samples * 8}));
            const auto normalize = [](const pm::Tensor& values)
            {
                const auto squared = (values * values).sum(1, true);
                return values / pm::where(squared.gt(0), squared.sqrt(), 1);
            };
            histogram = normalize(normalize(histogram).clamp(0, 0.2));
            if (root)
            {
                const auto sum = histogram.sum(1, true);
                histogram = (histogram / pm::where(sum.gt(0), sum, 1)).sqrt();
            }
            descriptors.narrow(0, begin, size).copy_(histogram);
        }
        return descriptors;
    }
} // namespace plamatch::tensor_detail
