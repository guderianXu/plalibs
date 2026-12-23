#include <algorithm>
#include <array>

#if __has_include(<plamatrix/tensor/ops/image_descriptors.h>)
#include <plamatrix/tensor/ops/image_descriptors.h>
#define PLAMATCH_HAS_MLDB498
#endif

#include "../compute/tensor_features.h"
#include "../compute/tensor_constants.h"

namespace plamatch::tensor_detail
{
    namespace
    {
        std::array<pm::Tensor, 3> levelValues(const pm::Tensor& image, const pm::Tensor& points)
        {
            const auto count = points.size(0);
            const std::array<std::vector<int>, 3> selected{
                {{0, 2, 4, 6, 8},
                 {1, 3, 5, 9, 12, 15, 19, 21, 23},
                 {0, 2, 4, 6, 7, 8, 10, 11, 13, 14, 16, 17, 18, 20, 22, 24}}};
            std::vector<float> rows, columns;
            for (std::size_t level = 0; level < selected.size(); ++level)
            {
                const int grid = level == 0 ? 3 : 5, cell_size = (grid + 19) / grid;
                for (const int cell : selected[level])
                {
                    for (int y = 0; y < cell_size; ++y)
                    {
                        for (int x = 0; x < cell_size; ++x)
                        {
                            rows.push_back(static_cast<float>(cell_size * (cell / grid) - 10 + y));
                            columns.push_back(static_cast<float>(cell_size * (cell % grid) - 10 + x));
                        }
                    }
                }
            }
            const auto total = static_cast<pm::Index>(rows.size());
            const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
            const auto constants = TensorConstants::get(
                "hct-cell-coordinates",
                image.device(),
                [&]
                {
                    return std::vector<pm::Tensor>{
                        pm::from_blob(rows.data(), {1, total}, options).to(image.device(), false, true),
                        pm::from_blob(columns.data(), {1, total}, options).to(image.device(), false, true)};
                });
            const auto row = constants[0], col = constants[1];
            const auto field = [&](Column c) { return column(points, c).view({count, 1}); };
            const auto angle = -field(Angle), sine = angle.sin(), cosine = angle.cos(), scale = field(Scale) * 1.1;
            const auto border = (field(Scale) + 0.5).to(pm::kInt64);
            auto x = ((col * cosine - row * sine) * scale + field(X)).to(pm::kInt64);
            auto y = ((col * sine + row * cosine) * scale + field(Y)).to(pm::kInt64);
            x = pm::where(
                x.lt(border), border, pm::where(x.gt(image.size(1) - 1 - border), image.size(1) - 1 - border, x));
            y = pm::where(
                y.lt(border), border, pm::where(y.gt(image.size(0) - 1 - border), image.size(0) - 1 - border, y));
            // Refined HCT points have a seven-scale border. Share addresses for
            // intensity and the four gradient samples across all three grids.
            const auto center = y * image.size(1) + x;
            const auto addresses = pm::stack({center,
                                              center + border,
                                              center - border,
                                              center + border * image.size(1),
                                              center - border * image.size(1)},
                                             2);
            const auto values = image.view({image.numel()})
                                    .index_select(0, addresses.view({addresses.numel()}))
                                    .view({count, total, 5});
            const auto dx = values.select(2, 1) - values.select(2, 2);
            const auto dy = values.select(2, 3) - values.select(2, 4);
            const auto channels = pm::stack({values.select(2, 0), cosine * dx + sine * dy, cosine * dy - sine * dx}, 1);
            std::array<pm::Tensor, 3> result;
            pm::Index begin = 0;
            for (std::size_t level = 0; level < result.size(); ++level)
            {
                const pm::Index samples = level == 0 ? 49 : 16, cells = static_cast<pm::Index>(selected[level].size());
                const auto cell_values = channels.narrow(2, begin, cells * samples).reshape({count, 3, cells, samples});
                // MLDB compares near-equal cell sums. Keep the original row-major
                // accumulation; generic parallel sum may change descriptor bits.
                result[level] = pm::ordered_sum(cell_values, 3);
                begin += cells * samples;
            }
            return result;
        }

        pm::Tensor compareCells(const pm::Tensor& values)
        {
            std::vector<pm::Index> first, second;
            for (pm::Index a = 0; a < values.size(2); ++a)
            {
                for (pm::Index b = a + 1; b < values.size(2); ++b)
                {
                    first.push_back(a);
                    second.push_back(b);
                }
            }
            const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64);
            const auto constants = TensorConstants::get(
                "hct-compare-" + std::to_string(values.size(2)),
                values.device(),
                [&]
                {
                    return std::vector<pm::Tensor>{
                        pm::from_blob(first.data(), {static_cast<pm::Index>(first.size())}, options)
                            .to(values.device(), false, true),
                        pm::from_blob(second.data(), {static_cast<pm::Index>(second.size())}, options)
                            .to(values.device(), false, true)};
                });
            const auto a = constants[0], b = constants[1];
            return values.index_select(2, a).gt(values.index_select(2, b)).view({values.size(0), 3 * a.numel()});
        }
    } // namespace

    pm::Tensor describeHct(const pm::Tensor& image, const pm::Tensor& points, const ExecutionOptions& execution)
    {
        if (points.size(0) == 0)
            return pm::empty({0, 64}, image.options().dtype(pm::kUInt8));
#ifdef PLAMATCH_HAS_MLDB498
        if (image.is_cuda() && image.dtype() == pm::kFloat32)
        {
            detail::checkCancelled(execution);
            return pm::mldb498(image, points.narrow(1, 0, 4));
        }
#endif
        auto descriptors = pm::empty({points.size(0), 64}, image.options().dtype(pm::kUInt8));
        const auto weights =
            TensorConstants::get("hct-bit-weights",
                                 image.device(),
                                 [&]
                                 {
                                     const auto options = image.options().dtype(pm::kInt64);
                                     return std::vector<pm::Tensor>{
                                         pm::ones({8}, options).bitwise_left_shift(indices(8, image)).view({1, 1, 8})};
                                 })[0];
        // 645 samples x 5 Int64 gather addresses per row, at most 25.2 MiB per CUDA batch.
        const pm::Index batch = image.is_cuda() ? 1024 : 128;
        for (pm::Index begin = 0; begin < points.size(0); begin += batch)
        {
            detail::checkCancelled(execution);
            const auto count = std::min(batch, points.size(0) - begin);
            const auto rows = points.narrow(0, begin, count);
            const auto levels = levelValues(image, rows);
            const auto a = compareCells(levels[0]), b = compareCells(levels[1]), c = compareCells(levels[2]);
            const auto bits =
                pm::cat({a, b, c, pm::zeros({count, 14}, a.options())}, 1).to(pm::kInt64).view({count, 64, 8});
            descriptors.narrow(0, begin, count).copy_((bits * weights).sum(2).to(pm::kUInt8));
        }
        return descriptors;
    }
} // namespace plamatch::tensor_detail
