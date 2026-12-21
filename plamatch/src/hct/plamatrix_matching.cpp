#include <algorithm>

#include "../compute/tensor_features.h"
#include "../compute/tensor_timing.h"

namespace plamatch::tensor_detail
{
    namespace
    {
        std::shared_ptr<const HctDeviceInput> prepare(const HctFeatures& features, pm::Device device,
                                                      HctDeviceCache& cache, const ExecutionOptions& execution)
        {
            // Never lock two indices at once. Publish only a fully initialized snapshot.
            std::lock_guard lock(cache.mutex);
            detail::checkCancelled(execution);
            if (cache.input && cache.input->xy.device() == device)
                return cache.input;
            const auto input = uploadMatch(features, device);
            auto ready = std::make_shared<HctDeviceInput>();
            ready->xy = input.xy;
            ready->source = input.source;
            ready->detector = input.detector;
#if defined(PLAMATRIX_TENSOR_DISTANCE_API)
            if (!device.is_cuda())
#endif
                ready->popcounts = hammingLookup(device, true);
            for (std::size_t group = 0; group < 2; ++group)
            {
                auto& rows = ready->rows[group];
                rows = compact(input.polarity.eq(group ? 1 : -1));
                if (rows.numel() >= 2)
                    ready->descriptors[group] = input.descriptor.index_select(0, rows);
            }
            detail::checkCancelled(execution);
            cache.input = ready;
            ++cache.uploads;
            return ready;
        }
    }

    MatchResult matchHct(const HctFeatures& first, const HctFeatures& second, const MatchOptions& options,
                         HctDeviceCache& firstCache, HctDeviceCache& secondCache)
    {
        const auto device = resolveDevice(options.execution);
        MatchResult result;
        result.execution = deviceName(device) + " (hamming, top-2, ratio, uniqueness, canonical";
        result.execution += options.localConsistency ? ", local filter)" : ")";
        if (first.keypoints.empty() || second.keypoints.empty())
            return result;
        const auto firstInput = prepare(first, device, firstCache, options.execution);
        const auto secondInput = prepare(second, device, secondCache, options.execution);
        const auto& a = *firstInput;
        const auto& b = *secondInput;
        std::vector<pm::Tensor> pairs, distances;
        const auto append = [&](const pm::Tensor& qrows,
                                const pm::Tensor& trows,
                                const DeviceNearest& nearest,
                                bool forward)
        {
            const auto chosen = nearest.indices.select(1, 0).clone();
            const auto best = nearest.distances.select(1, 0), next = nearest.distances.select(1, 1);
            auto pass = best.lt(next * options.ratio);
            auto counts = pm::zeros({trows.numel()}, chosen.options());
            counts.scatter_add_(0, chosen, pass.to(pm::kInt64));
            pass = pass.logical_and(counts.index_select(0, chosen).eq(1));
            const auto selected = compact(pass);
            const auto source = qrows.index_select(0, selected),
                       destination = trows.index_select(0, chosen.index_select(0, selected));
            pairs.push_back(forward ? pm::stack({source, destination}, 1) : pm::stack({destination, source}, 1));
            const auto winning = best.index_select(0, selected);
            distances.push_back(pm::stack({winning, winning / next.index_select(0, selected)}, 1));
        };
        StageTimer timer(Stage::Search);
#if defined(PLAMATRIX_TENSOR_DISTANCE_API)
        // Issue both polarity searches before consuming either. The event for the
        // first group lets its postprocessing overlap the next search.
        std::array<pm::TensorBatchJob, 2> searches;
        if (device.is_cuda())
        {
            pm::TensorStream stream(device);
            for (std::size_t group = 0; group < searches.size(); ++group)
            {
                detail::checkCancelled(options.execution);
                if (a.rows[group].numel() >= 2 && b.rows[group].numel() >= 2)
                    searches[group] = stream.nearest2(a.descriptors[group], b.descriptors[group],
                                                       pm::DistanceMetric::Hamming, true);
            }
        }
#endif
        for (std::size_t group = 0; group < 2; ++group)
        {
            detail::checkCancelled(options.execution);
            const auto& arows = a.rows[group];
            const auto& brows = b.rows[group];
            if (arows.numel() < 2 || brows.numel() < 2)
                continue;
            DeviceNearest reverse;
            const auto forward =
#if defined(PLAMATRIX_TENSOR_DISTANCE_API)
                device.is_cuda() ? finishNearest(searches[group], &reverse, options.execution) :
#endif
                nearestDevice(a.descriptors[group], b.descriptors[group], true, options.execution, &reverse,
                              &a.popcounts);
            append(arows, brows, forward, true);
            append(brows, arows, reverse, false);
        }
        timer.next(Stage::Count);
        if (pairs.empty())
            return result;
        auto pair = pm::cat(pairs, 0), distance = pm::cat(distances, 0);
        result.directionalCount = static_cast<std::size_t>(pair.size(0));
        if (pair.size(0) == 0)
            return result;
        const auto first_row = pair.select(1, 0).clone(), second_row = pair.select(1, 1).clone();
        const auto detector_a = a.detector.index_select(0, first_row),
                   detector_b = b.detector.index_select(0, second_row);
        auto order = stableOrder({detector_a, detector_b, distance.select(1, 0).clone()}, options.execution);
        const auto da = detector_a.index_select(0, order), db = detector_b.index_select(0, order);
        auto unique = pm::ones({pair.size(0)}, pair.options().dtype(pm::kBool));
        if (pair.size(0) > 1)
        {
            unique.narrow(0, 1, pair.size(0) - 1)
                .copy_(
                    da.narrow(0, 1, pair.size(0) - 1)
                        .clone()
                        .ne(da.narrow(0, 0, pair.size(0) - 1))
                        .logical_or(db.narrow(0, 1, pair.size(0) - 1).clone().ne(db.narrow(0, 0, pair.size(0) - 1))));
        }
        order = order.masked_select(unique);
        pair = pm::stack({a.source.index_select(0, first_row.index_select(0, order)),
                          b.source.index_select(0, second_row.index_select(0, order)),
                          first_row.index_select(0, order), second_row.index_select(0, order)},
                         1);
        distance = distance.index_select(0, order);
        order = stableOrder({pair.select(1, 0).clone(), pair.select(1, 1).clone()}, options.execution);
        pair = pair.index_select(0, order);
        distance = distance.index_select(0, order);
        result.beforeLocalFilter = static_cast<std::size_t>(pair.size(0));
        if (options.localConsistency)
        {
            timer.next(Stage::Local);
            const auto selected = localFilter(a.xy.index_select(0, pair.select(1, 0).clone()),
                                              b.xy.index_select(0, pair.select(1, 1).clone()),
                                              std::max(first.width, first.height),
                                              std::max(second.width, second.height),
                                              options.execution);
            pair = pair.index_select(0, selected);
            distance = distance.index_select(0, selected);
        }
        timer.next(Stage::Count);
        result.matches = exportMatches(pair, distance);
        return result;
    }
} // namespace plamatch::tensor_detail
