#include <stdexcept>
#include <tuple>

#include "tensor_features.h"

namespace plamatch::tensor_detail
{
    pm::Tensor indices(pm::Index count, const pm::Tensor& like)
    {
        return pm::arange(count, like.options().dtype(pm::kInt64));
    }

    pm::Tensor compact(const pm::Tensor& mask)
    {
        if (mask.dtype() != pm::kBool)
            throw std::invalid_argument("Tensor compaction requires a Bool mask");
        const auto options = mask.options().dtype(pm::kInt64);
        if (mask.numel() == 0)
            return pm::empty({0}, options);
        const auto locations = mask.view({mask.numel()}).nonzero();
        return locations.view({locations.numel()});
    }

    pm::Tensor roundAway(const pm::Tensor& values)
    {
        return pm::where(values.ge(0), (values + 0.5).floor(), -((-values + 0.5).floor()));
    }

    pm::Tensor prefixSum(const pm::Tensor& values)
    {
#if defined(PLAMATRIX_TENSOR_ORDERING_API)
        return pm::cumsum(values, 0);
#else
        auto result = values;
        for (pm::Index step = 1; step < values.size(0); step *= 2)
        {
            auto shape = values.sizes();
            shape[0] = step;
            result =
                result + pm::cat({pm::zeros(shape, values.options()), result.narrow(0, 0, values.size(0) - step)}, 0);
        }
        return result;
#endif
    }

    pm::Tensor prefixMax(const pm::Tensor& values)
    {
#if defined(PLAMATRIX_TENSOR_ORDERING_API)
        return std::get<0>(pm::cummax(values, 0));
#else
        auto result = values;
        for (pm::Index step = 1; step < values.size(0); step *= 2)
        {
            const auto previous =
                pm::cat({pm::zeros({step}, values.options()), result.narrow(0, 0, values.size(0) - step)}, 0);
            result = pm::where(result.gt(previous), result, previous);
        }
        return result;
#endif
    }

    pm::Tensor stableOrder(const std::vector<pm::Tensor>& keys, const ExecutionOptions& execution)
    {
        const auto count = keys.at(0).numel();
        if (count < 2)
            return indices(count, keys[0]);
#if defined(PLAMATRIX_TENSOR_ORDERING_API)
        if (keys[0].is_cpu() || keys[0].is_cuda())
        {
            pm::Tensor order;
            // Stable passes from the least significant key preserve the original
            // feature order for ties. Only permutations move between passes.
            for (auto key = keys.rbegin(); key != keys.rend(); ++key)
            {
                detail::checkCancelled(execution);
                const auto flat = key->reshape({count});
                if (key == keys.rbegin())
                    order = pm::argsort(flat);
                else
                    order = order.index_select(0, pm::argsort(flat.index_select(0, order)));
            }
            return order;
        }
#endif
        auto order = indices(count, keys[0]);
        if (count <= 512)
        {
            // Small feature sets favor one bounded all-pairs rank over dozens of
            // sorting-network rounds. Original row identity breaks ties exactly.
            auto before = order.view({1, count}).lt(order.view({count, 1}));
            for (auto key = keys.rbegin(); key != keys.rend(); ++key)
            {
                detail::checkCancelled(execution);
                const auto a = key->reshape({count, 1}), b = key->reshape({1, count});
                before = pm::where(a.eq(b), before, b.lt(a));
            }
            const auto rank = before.to(pm::kInt64).sum(1);
            auto sorted = pm::zeros({count}, order.options());
            sorted.scatter_add_(0, rank, order);
            return sorted;
        }
        pm::Index padded = 1;
        while (padded < count)
            padded *= 2;
        const auto positions = indices(padded, keys[0]);
        order = positions;
        // Bitonic network over a device permutation. Padding is always ordered
        // last; original row identity is the stable final key. No host sort.
        for (pm::Index width = 2; width <= padded; width *= 2)
        {
            for (pm::Index step = width / 2; step > 0; step /= 2)
            {
                detail::checkCancelled(execution);
                const auto peer = order.index_select(0, positions.bitwise_xor(step));
                const auto left = order.clamp(0, count - 1), right = peer.clamp(0, count - 1);
                auto less = order.lt(peer);
                for (auto key = keys.rbegin(); key != keys.rend(); ++key)
                {
                    const auto a = key->index_select(0, left), b = key->index_select(0, right);
                    less = pm::where(a.eq(b), less, a.lt(b));
                }
                const auto valid = order.lt(count), peer_valid = peer.lt(count);
                less = pm::where(valid.eq(peer_valid), less, valid);
                const auto want_min = positions.bitwise_and(width).eq(0).eq(positions.bitwise_and(step).eq(0));
                order = pm::where(pm::where(want_min, less.logical_not(), less), peer, order);
            }
        }
        return order.narrow(0, 0, count).contiguous();
    }

    pm::Tensor canonicalSources(const pm::Tensor& detector, const ExecutionOptions& execution)
    {
        if (detector.numel() == 0)
            return detector;
        const auto order = stableOrder({detector}, execution);
        const auto sorted = detector.index_select(0, order);
        const auto previous =
            pm::cat({pm::full({1}, -1, sorted.options()), sorted.narrow(0, 0, sorted.numel() - 1)}, 0);
        const auto start = prefixMax(pm::where(sorted.ne(previous), indices(sorted.numel(), sorted), 0));
        const auto sources = order.index_select(0, start);
        if (detector.device().type() == pm::kCUDA && detector.numel() <= 512)
        {
            // order is a permutation: one exact integer value per destination.
            // Invert it without a second all-pairs ranking operation.
            auto result = pm::zeros({detector.numel()}, sources.options());
            result.scatter_add_(0, order, sources);
            return result;
        }
        return sources.index_select(0, stableOrder({order}, execution));
    }

    pm::Tensor column(const pm::Tensor& points, Column which)
    {
        const auto result = points.select(1, static_cast<pm::Index>(which));
        // A singleton column is logically contiguous but may have nonzero
        // storage offset. Materialize it before candidate comparisons.
        return points.size(0) == 1 ? result.clone() : result;
    }

    pm::Tensor sourceFactor(const pm::Tensor& points, float source_scale)
    {
        return pm::ones({points.size(0)}, points.options().dtype(pm::kInt64))
                   .bitwise_left_shift(column(points, Octave).to(pm::kInt64))
                   .to(pm::kFloat32) *
               source_scale;
    }

    DeviceFeatures take(const DeviceFeatures& features, const pm::Tensor& rows)
    {
        return {features.points.index_select(0, rows),
                features.detector.index_select(0, rows),
                features.descriptor.defined() ? features.descriptor.index_select(0, rows) : pm::Tensor{}};
    }

    pm::Tensor sample(const pm::Tensor& image, const pm::Tensor& x, const pm::Tensor& y)
    {
        const auto xx = x.to(pm::kInt64).clamp(0, image.size(1) - 1);
        const auto yy = y.to(pm::kInt64).clamp(0, image.size(0) - 1);
        const auto addresses = yy * image.size(1) + xx;
        return image.view({image.numel()})
            .index_select(0, addresses.reshape({addresses.numel()}))
            .view(addresses.sizes());
    }

    std::pair<pm::Tensor, pm::Tensor> sampleGradient(const pm::Tensor& image, const pm::Tensor& x, const pm::Tensor& y)
    {
        // Orientation/descriptor callers mask non-interior samples. Share the
        // integer center/address calculation across all four gradient neighbors.
        const auto xx = x.to(pm::kInt64).clamp(1, image.size(1) - 2);
        const auto yy = y.to(pm::kInt64).clamp(1, image.size(0) - 2);
        const auto center = yy * image.size(1) + xx;
        const auto addresses = pm::stack({center + 1, center - 1, center + image.size(1), center - image.size(1)}, -1);
        auto shape = x.sizes();
        shape.push_back(4);
        const auto values =
            image.view({image.numel()}).index_select(0, addresses.view({addresses.numel()})).view(shape);
        return {values.select(-1, 0) - values.select(-1, 1), values.select(-1, 2) - values.select(-1, 3)};
    }

    pm::Tensor sampleBilinear(const pm::Tensor& image, const pm::Tensor& x, const pm::Tensor& y)
    {
        const auto xx = x.clamp(0, image.size(1) - 1), yy = y.clamp(0, image.size(0) - 1);
        const auto x0 = xx.floor(), y0 = yy.floor(), fx = xx - x0, fy = yy - y0;
        return (1 - fy) * ((1 - fx) * sample(image, x0, y0) + fx * sample(image, x0 + 1, y0)) +
               fy * ((1 - fx) * sample(image, x0, y0 + 1) + fx * sample(image, x0 + 1, y0 + 1));
    }
} // namespace plamatch::tensor_detail
