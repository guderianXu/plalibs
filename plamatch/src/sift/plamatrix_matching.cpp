#include "../compute/tensor_features.h"
#include "../compute/tensor_timing.h"

namespace plamatch::tensor_detail
{
    MatchResult matchSift(const SiftFeatures& first, const SiftFeatures& second, const MatchOptions& options)
    {
        const auto device = resolveDevice(options.execution);
        MatchResult result;
        result.execution =
            deviceName(device) + (options.mutual ? " (l2, top-2, ratio, mutual)" : " (l2, top-2, ratio)");
        if (first.keypoints.empty() || second.keypoints.empty())
            return result;
        const auto a = uploadMatch(first, device), b = uploadMatch(second, device);
        DeviceNearest reverse;
        StageTimer timer(Stage::Search);
        const auto forward = nearestDevice(a.descriptor, b.descriptor, false, options.execution,
                                           options.mutual ? &reverse : nullptr);
        timer.next(Stage::Count);
        const auto ratio = double(options.ratio) * options.ratio;
        const auto passes = [&](const DeviceNearest& nearest)
        {
            return nearest.distances.select(1, 1).isfinite().logical_and(
                nearest.distances.select(1, 0).lt(nearest.distances.select(1, 1) * ratio));
        };
        const auto directional = passes(forward);
        result.directionalCount = static_cast<std::size_t>(directional.to(pm::kInt64).sum().item<pm::Index>());
        auto keep = directional;
        const auto targets = forward.indices.select(1, 0).clone();
        if (options.mutual)
        {
            keep = keep.logical_and(reverse.indices.select(1, 0)
                                        .clone()
                                        .index_select(0, targets)
                                        .eq(indices(first.keypoints.size(), targets)))
                       .logical_and(passes(reverse).index_select(0, targets));
        }
        const auto rows = compact(keep);
        const auto pairs = pm::stack({rows, targets.index_select(0, rows)}, 1);
        const auto selected = forward.distances.index_select(0, rows);
        const auto distance = selected.select(1, 0).sqrt();
        const auto fraction = distance / selected.select(1, 1).sqrt();
        result.matches = exportMatches(pairs, pm::stack({distance, fraction}, 1));
        result.beforeLocalFilter = result.matches.size();
        return result;
    }
} // namespace plamatch::tensor_detail
