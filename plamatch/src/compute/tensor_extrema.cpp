#include <algorithm>

#include "tensor_features.h"

namespace plamatch::tensor_detail
{
    pm::Tensor seedSift(const pm::Tensor& volume, int intervals, double threshold)
    {
        const auto h = volume.size(1), w = volume.size(2);
        auto options = pm::LocalExtremaOptions(3).strict(true).exclude_border(true);
        const auto maxima = pm::local_extrema3d(volume, options.maxima(true).minima(false));
        const auto minima = pm::local_extrema3d(volume, options.maxima(false).minima(true));
        auto keep = maxima.logical_and(volume.gt(0))
                        .logical_or(minima.logical_and(volume.le(0)))
                        .logical_and(volume.abs().ge(threshold));
        const auto coords = keep.narrow(0, 1, intervals).narrow(1, 5, h - 10).narrow(2, 5, w - 10).nonzero();
        return pm::stack(
            {coords.select(1, 0).clone() + 1, coords.select(1, 1).clone() + 5, coords.select(1, 2).clone() + 5}, 1);
    }

    pm::Tensor seedHct(const pm::Tensor& volume, const ExecutionOptions& execution)
    {
#if defined(PLAMATRIX_TENSOR_BLOCK_EXTREMA_API)
        if (volume.is_cuda() && volume.size(0) == 5)
        {
            detail::checkCancelled(execution);
            auto seeds = pm::block_extrema3d(volume, 2);
            detail::checkCancelled(execution);
            return seeds;
        }
#endif
        const auto s = volume.size(0), h = volume.size(1), w = volume.size(2);
        const auto by = (h - 3) / 2, bx = (w - 3) / 2, blocks = 2 * by * bx;
        const auto windows = volume.narrow(0, 1, 4)
                                 .narrow(1, 2, by * 2)
                                 .narrow(2, 2, bx * 2)
                                 .unfold(0, 2, 2)
                                 .unfold(1, 2, 2)
                                 .unfold(2, 2, 2)
                                 .contiguous()
                                 .view({blocks, 8});
        const auto [maximum, max_arg] = windows.max(1);
        const auto [minimum, min_arg] = windows.min(1);
        const auto options = volume.options().dtype(pm::kInt64);
        const auto zero = pm::zeros({2, by, bx}, options);
        const auto origins = (pm::arange(1, 5, 2, options).view({2, 1, 1}) + zero).view({blocks});
        const auto originy = (pm::arange(2, 2 + by * 2, 2, options).view({1, by, 1}) + zero).view({blocks});
        const auto originx = (pm::arange(2, 2 + bx * 2, 2, options).view({1, 1, bx}) + zero).view({blocks});
        const auto flat = volume.view({s * h * w});
        std::vector<pm::Index> dxs, dys, dss;
        for (int ds = -1; ds <= 1; ++ds)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    if (ds != 0 || dy != 0 || dx != 0)
                    {
                        dxs.push_back(dx);
                        dys.push_back(dy);
                        dss.push_back(ds);
                    }
        const auto host = pm::TensorOptions().dtype(pm::kInt64).device(pm::kCPU);
        const auto dx = pm::from_blob(dxs.data(), {1, 26}, host).to(volume.device());
        const auto dy = pm::from_blob(dys.data(), {1, 26}, host).to(volume.device());
        const auto ds = pm::from_blob(dss.data(), {1, 26}, host).to(volume.device());
        const auto shifts = ds * (h * w) + dy * w + dx;
        const auto select = [&](const pm::Tensor& values, const pm::Tensor& arg, bool is_max)
        {
            const auto levels = origins + arg.bitwise_right_shift(2);
            const auto ys = originy + arg.bitwise_right_shift(1).bitwise_and(1);
            const auto xs = originx + arg.bitwise_and(1);
            const auto indices = levels * (h * w) + ys * w + xs;
            auto keep = levels.le(3)
                            .logical_and(xs.lt(w - 2))
                            .logical_and(ys.lt(h - 2))
                            .logical_and(is_max ? values.ge(0) : values.le(0));
            if (!is_max)
            {
                keep = keep.logical_and(arg.ne(max_arg));
            }
            if (blocks <= 32768)
            {
                // Small images amortize dispatch with a neighbor axis. Bound each
                // temporary to 4096*26 elements; retain the streaming large-image path.
                std::vector<pm::Tensor> batches;
                for (pm::Index begin = 0; begin < blocks; begin += 4096)
                {
                    detail::checkCancelled(execution);
                    const auto count = std::min<pm::Index>(4096, blocks - begin);
                    const auto batch = [&](const pm::Tensor& t) { return t.narrow(0, begin, count).view({count, 1}); };
                    const auto ns = batch(levels) + ds, ny = batch(ys) + dy, nx = batch(xs) + dx;
                    const auto inside = ns.ge(batch(origins))
                                            .logical_and(ns.lt(batch(origins) + 2))
                                            .logical_and(ny.ge(batch(originy)))
                                            .logical_and(ny.lt(batch(originy) + 2))
                                            .logical_and(nx.ge(batch(originx)))
                                            .logical_and(nx.lt(batch(originx) + 2));
                    const auto addresses = (batch(indices) + shifts).clamp(0, s * h * w - 1);
                    const auto adjacent = flat.index_select(0, addresses.view({count * 26})).view({count, 26});
                    const auto valid =
                        inside.logical_or(is_max ? batch(values).gt(adjacent) : batch(values).lt(adjacent));
                    batches.push_back(valid.to(pm::kInt64).sum(1).eq(26));
                }
                keep = keep.logical_and(pm::cat(batches, 0));
                return std::pair{pm::stack({levels, ys, xs}, 1), keep};
            }
            for (int ds = -1; ds <= 1; ++ds)
            {
                detail::checkCancelled(execution);
                for (int dy = -1; dy <= 1; ++dy)
                {
                    for (int dx = -1; dx <= 1; ++dx)
                    {
                        if (ds == 0 && dy == 0 && dx == 0)
                        {
                            continue;
                        }
                        const auto ns = levels + ds, ny = ys + dy, nx = xs + dx;
                        const auto inside = ns.ge(origins)
                                                .logical_and(ns.lt(origins + 2))
                                                .logical_and(ny.ge(originy))
                                                .logical_and(ny.lt(originy + 2))
                                                .logical_and(nx.ge(originx))
                                                .logical_and(nx.lt(originx + 2));
                        const auto adjacent =
                            flat.index_select(0, (ns * (h * w) + ny * w + nx).clamp(0, s * h * w - 1));
                        keep = keep.logical_and(inside.logical_or(is_max ? values.gt(adjacent) : values.lt(adjacent)));
                    }
                }
            }
            return std::pair{pm::stack({levels, ys, xs}, 1), keep};
        };
        const auto [max_indices, max_keep] = select(maximum, max_arg, true);
        const auto [min_indices, min_keep] = select(minimum, min_arg, false);
        // Interleave maxima/minima so first-tie and source-block scan order match HCT.
        return pm::stack({max_indices, min_indices}, 1)
            .masked_select(pm::stack({max_keep, min_keep}, 1).view({blocks, 2, 1}))
            .view({-1, 3});
    }

    namespace
    {
        std::vector<Seed> downloadSeeds(const pm::Tensor& tensor)
        {
            const auto host = tensor.cpu();
            const auto* data = host.data_ptr<pm::Index>();
            std::vector<Seed> seeds;
            for (pm::Index i = 0; i < host.size(0); ++i)
            {
                seeds.push_back({static_cast<int>(data[i * 3]),
                                 static_cast<int>(data[i * 3 + 1]),
                                 static_cast<int>(data[i * 3 + 2])});
            }
            return seeds;
        }
    } // namespace

    std::vector<Seed> siftSeeds(const pm::Tensor& volume, int intervals, double threshold)
    {
        return downloadSeeds(seedSift(volume, intervals, threshold));
    }

    std::vector<Seed> hctSeeds(const pm::Tensor& volume, const ExecutionOptions& execution)
    {
        return downloadSeeds(seedHct(volume, execution));
    }
} // namespace plamatch::tensor_detail
