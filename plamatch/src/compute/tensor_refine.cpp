#include <cmath>
#include <stdexcept>

#include <plamatrix/linalg.h>

#include "tensor_features.h"

namespace plamatch::tensor_detail
{
    namespace
    {
        struct Derivatives
        {
            pm::Tensor center, gx, gy, gs, xx, yy, ss, xy, xs, ys;
        };

        Derivatives derivatives(
            const pm::Tensor& volume, const pm::Tensor& x, const pm::Tensor& y, const pm::Tensor& level, bool hct)
        {
            const auto h = volume.size(1), w = volume.size(2);
            const auto flat = volume.view({volume.numel()});
            // Gather the 19-point stencil once instead of rebuilding/clamping
            // addresses for every derivative (including repeated neighbors).
            // Out-of-range SIFT iterates are already inactive; clamp their center
            // to an interior voxel so their unused stencil remains in bounds.
            constexpr int deltas[][3] = {{0, 0, 0},
                                         {1, 0, 0},
                                         {-1, 0, 0},
                                         {0, 1, 0},
                                         {0, -1, 0},
                                         {0, 0, 1},
                                         {0, 0, -1},
                                         {1, 1, 0},
                                         {-1, 1, 0},
                                         {1, -1, 0},
                                         {-1, -1, 0},
                                         {1, 0, 1},
                                         {-1, 0, 1},
                                         {1, 0, -1},
                                         {-1, 0, -1},
                                         {0, 1, 1},
                                         {0, -1, 1},
                                         {0, 1, -1},
                                         {0, -1, -1}};
            std::array<pm::Index, 19> offsets{};
            for (std::size_t i = 0; i < offsets.size(); ++i)
                offsets[i] = deltas[i][2] * (h * w) + deltas[i][1] * w + deltas[i][0];
            const auto shifts =
                pm::from_blob(offsets.data(), {1, 19}, pm::TensorOptions().dtype(pm::kInt64).device(pm::kCPU))
                    .to(volume.device());
            const auto centers =
                (level.clamp(1, volume.size(0) - 2) * (h * w) + y.clamp(1, h - 2) * w + x.clamp(1, w - 2))
                    .view({x.numel(), 1});
            const auto addresses = centers + shifts;
            const auto stencil = flat.index_select(0, addresses.view({addresses.numel()})).view({x.numel(), 19});
            const auto value = [&](int dx, int dy, int ds)
            {
                for (pm::Index i = 0; i < 19; ++i)
                    if (deltas[i][0] == dx && deltas[i][1] == dy && deltas[i][2] == ds)
                        return stencil.select(1, i);
                throw std::logic_error("Invalid refinement stencil offset");
            };
            Derivatives d;
            d.center = value(0, 0, 0);
            d.gx = (value(1, 0, 0) - value(-1, 0, 0)) * 0.5;
            d.gy = (value(0, 1, 0) - value(0, -1, 0)) * 0.5;
            d.gs = (value(0, 0, 1) - value(0, 0, -1)) * 0.5;
            d.xx = value(1, 0, 0) + value(-1, 0, 0) - d.center * 2;
            d.yy = value(0, 1, 0) + value(0, -1, 0) - d.center * 2;
            d.ss = value(0, 0, 1) + value(0, 0, -1) - d.center * 2;
            d.xy = hct ? (value(-1, -1, 0) + ((value(1, 1, 0) - value(-1, 1, 0)) - value(1, -1, 0))) * 0.25
                       : (value(1, 1, 0) - value(-1, 1, 0) - value(1, -1, 0) + value(-1, -1, 0)) * 0.25;
            d.xs = (value(1, 0, 1) - value(-1, 0, 1) - value(1, 0, -1) + value(-1, 0, -1)) * 0.25;
            d.ys = (value(0, 1, 1) - value(0, -1, 1) - value(0, 1, -1) + value(0, -1, -1)) * 0.25;
            return d;
        }

        pm::Tensor pack(const pm::Tensor& x,
                        const pm::Tensor& y,
                        const pm::Tensor& scale,
                        const pm::Tensor& response,
                        const pm::Tensor& level,
                        int octave,
                        const pm::Tensor& polarity)
        {
            const auto zero = pm::zeros(x.sizes(), x.options());
            return pm::stack({x, y, scale, zero, response, level.to(pm::kFloat32), zero + octave, polarity, zero}, 1);
        }

        std::pair<pm::Tensor, pm::Tensor> solve(const Derivatives& d)
        {
            const auto h = pm::stack(
                {pm::stack({d.xx, d.xy, d.xs}, 1), pm::stack({d.xy, d.yy, d.ys}, 1), pm::stack({d.xs, d.ys, d.ss}, 1)},
                1);
            auto [offset, info] =
                pm::linalg::solve_ex(h, -pm::stack({d.gx, d.gy, d.gs}, 1).view({d.center.numel(), 3, 1}));
            return {offset.view({d.center.numel(), 3}), info};
        }
    } // namespace

    pm::Tensor refineHct(const pm::Tensor& volume, const pm::Tensor& seeds, int octave)
    {
        if (seeds.size(0) == 0)
            return pm::empty({0, Columns}, volume.options());
        const auto level = seeds.select(1, 0).clone(), y = seeds.select(1, 1).clone(), x = seeds.select(1, 2).clone();
        const auto d = derivatives(volume, x, y, level, true);
        const auto xz = d.xy * d.ys - d.yy * d.xs, xx = d.yy * d.ss - d.ys * d.ys;
        const auto xy = d.xs * d.ys - d.ss * d.xy;
        const auto determinant = d.xx * xx - (d.ss * d.xy - d.xs * d.ys) * d.xy + xz * d.xs;
        const auto inverse = 1 / pm::where(determinant.ne(0), determinant, 1);
        const auto ox = -(xz * d.gs + (xy * d.gy + xx * d.gx)) * inverse;
        const auto yz = d.xy * d.xs - d.ys * d.xx;
        const auto oy = -((xy * d.gx + (d.ss * d.xx - d.xs * d.xs) * d.gy) + yz * d.gs) * inverse;
        const auto os = -(yz * d.gy + xz * d.gx + (d.xx * d.yy - d.xy * d.xy) * d.gs) * inverse;
        const auto px = (ox + x.to(pm::kFloat32)) + 0.5, py = (oy + y.to(pm::kFloat32)) + 0.5;
        const auto scale = ((level.to(pm::kFloat32) + os) * (std::log(2.0) / 3)).exp() * 1.6;
        const auto response = d.center + (d.gs * os + (d.gy * oy + d.gx * ox)) * 0.5;
        const auto spatial = d.xx * d.yy - d.xy * d.xy, trace = d.xx + d.yy;
        auto keep = determinant.ne(0)
                        .logical_and(ox.abs().le(1))
                        .logical_and(oy.abs().le(1))
                        .logical_and(os.abs().le(1))
                        .logical_and(spatial.gt(0))
                        .logical_and((trace * trace / spatial).lt(12.1))
                        .logical_and(px.ge(scale * 7))
                        .logical_and(py.ge(scale * 7))
                        .logical_and(px.le(volume.size(2) - scale * 7))
                        .logical_and(py.le(volume.size(1) - scale * 7))
                        .logical_and(response.isfinite())
                        .logical_and(scale.isfinite());
        return pack(px, py, scale, response.abs() * 3, level, octave, pm::where(response.lt(0), -1.0, 1.0))
            .index_select(0, compact(keep));
    }

    pm::Tensor refineSift(const pm::Tensor& volume, const pm::Tensor& seeds, int octave, const SiftOptions& options)
    {
        const auto count = seeds.size(0);
        if (count == 0)
            return pm::empty({0, Columns}, volume.options());
        auto level = seeds.select(1, 0).clone(), y = seeds.select(1, 1).clone(), x = seeds.select(1, 2).clone();
        auto active = pm::ones({count}, volume.options().dtype(pm::kBool));
        auto converged = pm::zeros({count}, active.options());
        for (int iteration = 0; iteration < 5; ++iteration)
        {
            detail::checkCancelled(options.execution);
            active = active.logical_and(x.ge(5))
                         .logical_and(y.ge(5))
                         .logical_and(x.lt(volume.size(2) - 5))
                         .logical_and(y.lt(volume.size(1) - 5))
                         .logical_and(level.ge(1))
                         .logical_and(level.le(options.intervals));
            const auto [offset, info] = solve(derivatives(volume, x, y, level, false));
            const auto ox = offset.select(1, 0), oy = offset.select(1, 1), os = offset.select(1, 2);
            active = active.logical_and(info.eq(0))
                         .logical_and(ox.isfinite())
                         .logical_and(oy.isfinite())
                         .logical_and(os.isfinite())
                         .logical_and(ox.abs().le(10))
                         .logical_and(oy.abs().le(10))
                         .logical_and(os.abs().le(10));
            const auto done = ox.abs().lt(0.5).logical_and(oy.abs().lt(0.5)).logical_and(os.abs().lt(0.5));
            converged = converged.logical_or(active.logical_and(done));
            const auto move = active.logical_and(converged.logical_not());
            // One scheduling flag suffices; do not build a full row list just
            // to ask whether another iteration is needed. No moves also means
            // all three coordinate updates below would add zero.
            if (!move.max().item<bool>())
                break;
            x = x + roundAway(pm::where(move, ox, 0)).to(pm::kInt64);
            y = y + roundAway(pm::where(move, oy, 0)).to(pm::kInt64);
            level = level + roundAway(pm::where(move, os, 0)).to(pm::kInt64);
        }
        const auto d = derivatives(volume, x, y, level, false);
        const auto [offset, info] = solve(d);
        const auto ox = offset.select(1, 0), oy = offset.select(1, 1), os = offset.select(1, 2);
        const auto contrast = d.center + (d.gx * ox + d.gy * oy + d.gs * os) * 0.5;
        const auto spatial = d.xx * d.yy - d.xy * d.xy, trace = d.xx + d.yy;
        const auto keep =
            converged.logical_and(active)
                .logical_and(info.eq(0))
                .logical_and(contrast.isfinite())
                .logical_and((contrast.abs() * options.intervals).ge(options.contrastThreshold))
                .logical_and(spatial.gt(0))
                .logical_and(
                    (trace * trace * options.edgeThreshold).lt(spatial * std::pow(options.edgeThreshold + 1, 2)));
        const auto scale = ((level.to(pm::kFloat32) + os) * (std::log(2.0) / options.intervals)).exp() * options.sigma;
        auto points = pack(x.to(pm::kFloat32) + ox,
                           y.to(pm::kFloat32) + oy,
                           scale,
                           contrast.abs(),
                           level,
                           octave,
                           pm::ones({count}, volume.options()))
                          .index_select(0, compact(keep));
        if (points.size(0) < 2)
            return points;
        points = points.index_select(
            0, stableOrder({column(points, Level), column(points, Y), column(points, X)}, options.execution));
        // Converged duplicate seeds normally share identical integer location and
        // offsets. Preserve sorted order and the CPU's 1e-4 duplicate tolerance.
        const auto previous = points.narrow(0, 0, points.size(0) - 1), next = points.narrow(0, 1, points.size(0) - 1);
        const auto duplicate = column(next, Level)
                                   .eq(column(previous, Level))
                                   .logical_and((column(next, X) - column(previous, X)).abs().lt(1e-4))
                                   .logical_and((column(next, Y) - column(previous, Y)).abs().lt(1e-4));
        const auto retain = pm::cat({pm::ones({1}, duplicate.options()), duplicate.logical_not()}, 0);
        return points.index_select(0, compact(retain));
    }
} // namespace plamatch::tensor_detail
