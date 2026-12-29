#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <future>

#if __has_include(<plamatrix/tensor/ops/hct_guided.h>)
#include <plamatrix/tensor/ops/hct_guided.h>
#endif

#include "guided_internal.h"
#include "../compute/tensor_features.h"
#include "../compute/tensor_transfer.h"

namespace plamatch::hct_detail
{
    namespace pm = plamatrix;
    using tensor_detail::transfer;

    struct GuidedResident
    {
        GuidedLayout layout;
        pm::Tensor packed, codes, offsets;
        // The public detail vectors can change in place. Keep an exact host
        // snapshot of just the fields used by the cached permutation and data.
        std::vector<BinaryDescriptor> bytes;
        std::vector<std::array<double, 3>> locations;

        bool current(const HctFeatures& f, pm::Device device) const
        {
            if (packed.device() != device || bytes.size() != f.descriptors.size() ||
                std::memcmp(bytes.data(), f.descriptors.data(), bytes.size() * sizeof(BinaryDescriptor)) != 0)
                return false;
            for (std::size_t i = 0; i < locations.size(); ++i)
            {
                const auto& p = f.keypoints[i];
                const auto& q = locations[i];
                if (p.x != q[0] || p.y != q[1] || p.polarity != q[2]) return false;
            }
            return true;
        }
    };

    namespace
    {
        using Resident = std::shared_ptr<const GuidedResident>;
        using Plans = std::array<GuidedPlan, 2>;

        Resident prepare(const GuidedHctIndex& image, pm::Device device, const ExecutionOptions& execution,
                         const pm::Tensor* source = nullptr, std::span<const std::int64_t> rows = {},
                         std::span<const std::int64_t> seeds = {})
        {
            static_assert(sizeof(BinaryDescriptor) == 64);
            auto& cache = GuidedAccess::cache(image);
            std::lock_guard lock(cache.mutex);
            detail::checkCancelled(execution);
            const auto& f = image.detail;
            if (cache.input && cache.input->current(f, device)) return cache.input;
            auto ready = std::make_shared<GuidedResident>();
            ready->layout = layoutGuided(image, execution);
            ready->bytes = f.descriptors;
            ready->locations.reserve(f.keypoints.size());
            for (const auto& p : f.keypoints)
                ready->locations.push_back({p.x, p.y, double(p.polarity)});
            const auto host = pm::TensorOptions().device(pm::kCPU);
            const auto n = static_cast<pm::Index>(f.descriptors.size());
            // One gather reads both levels from the original MLDB Tensor.
            // Upload the selection and geometry, never the descriptor bytes.
            if (source)
            {
                std::vector<std::int64_t> ids;
                ids.reserve(rows.size() + seeds.size());
                for (auto i : ready->layout.rows) ids.push_back(rows[i]);
                ids.insert(ids.end(), seeds.begin(), seeds.end());
                const auto count = static_cast<pm::Index>(ids.size());
                const auto index = transfer(pm::from_blob(ids.data(), {count}, host.dtype(pm::kInt64)), device);
                const auto gathered = source->index_select(0, index);
                ready->packed = gathered.narrow(0, 0, n);
                GuidedAccess::preloadSeeds(image, gathered.narrow(0, n, count - n), execution);
            }
            else
            {
                std::vector<BinaryDescriptor> packed;
                packed.reserve(f.descriptors.size());
                for (auto i : ready->layout.rows) packed.push_back(f.descriptors[i]);
                ready->packed = transfer(pm::from_blob(packed.data(), {n, 64}, host.dtype(pm::kUInt8)),
                                         device, device.is_cpu());
            }
#ifdef PLAMATRIX_TENSOR_HCT_GRID_API
            if (device.is_cuda())
            {
                auto& layout = ready->layout;
                layout.deviceGrid = true;
                const auto size = static_cast<pm::Index>(layout.starts.size());
                auto& data = layout.sourceCells;
                data.insert(data.end(), layout.starts.begin(), layout.starts.end());
                const auto grid = transfer(pm::from_blob(data.data(), {n + size}, host.dtype(pm::kInt32)), device);
                ready->codes = grid.narrow(0, 0, n);
                ready->offsets = grid.narrow(0, n, size);
                std::vector<std::int32_t>().swap(layout.sourceCells);
                std::vector<std::int32_t>().swap(layout.starts);
            }
#endif
            detail::checkCancelled(execution);
            cache.input = ready;
            ++cache.builds;
            return ready;
        }

        Plans predict(const GuidedHctIndex& first, const GuidedHctIndex& second, const GuidedLayout& a,
                      const GuidedLayout& b, const MatchResult& matches, const ExecutionOptions& execution)
        {
            detail::checkCancelled(execution);
            std::vector<geometry_detail::Pair> seeds;
            seeds.reserve(matches.matches.size());
            for (const auto& m : matches.matches)
            {
                const auto& p = first.seeds.features().keypoints[m.first];
                const auto& q = second.seeds.features().keypoints[m.second];
                seeds.push_back({{p.x + 0.5, p.y + 0.5}, {q.x + 0.5, q.y + 0.5}});
            }
            const auto plan = [&](const auto& query, const auto& target, const auto& from, const auto& to)
            {
#ifdef PLAMATRIX_TENSOR_HCT_GRID_API
                if (from.deviceGrid) return gridGuided(target, from, to, seeds, execution);
#endif
                GuidedPlan result;
                result.ranges = planGuided(query, target, from, to, seeds, execution);
                return result;
            };
            auto forward = plan(first, second, a, b);
            for (auto& seed : seeds) std::swap(seed.a, seed.b);
            return {std::move(forward), plan(second, first, b, a)};
        }

        void append(const GuidedResident& query, const GuidedResident& target, bool forward,
                    const pm::Tensor& result, pm::Index begin, pm::Index n, MatchResult& out)
        {
            const auto* values = result.data_ptr<std::int32_t>();
            for (pm::Index k = 0; k < n; ++k)
            {
                const auto* row = values + 3 * k;
                if (row[0] < 0) continue;
                const auto i = static_cast<std::size_t>(query.layout.rows[begin + k]);
                const auto j = static_cast<std::size_t>(target.layout.rows[row[0]]);
                const auto left = forward ? i : j, right = forward ? j : i;
                out.matches.push_back({left, right, double(row[1]), left, right, double(row[1]) / row[2]});
            }
        }

        void direction(const GuidedResident& query, const GuidedResident& target, GuidedPlan& plan,
                       bool forward, const MatchOptions& options, MatchResult& out)
        {
#if __has_include(<plamatrix/tensor/ops/hct_guided.h>)
            detail::checkCancelled(options.execution);
            const auto count = query.packed.size(0);
            const auto host = pm::TensorOptions().device(pm::kCPU);
            const auto device = query.packed.device();
            pm::Tensor data;
#ifdef PLAMATRIX_TENSOR_HCT_GRID_API
            if (query.codes.defined())
            {
                const auto cells = static_cast<pm::Index>(plan.cells.size());
                data = transfer(pm::from_blob(plan.cells.data(), {cells, 4}, host.dtype(pm::kFloat32)), device);
            }
            else
#endif
                data = transfer(pm::from_blob(plan.ranges.data(), {count, 6}, host.dtype(pm::kInt32)), device);
            const auto search = [&](pm::Index begin, pm::Index n)
            {
                const auto input = query.packed.narrow(0, begin, n);
#ifdef PLAMATRIX_TENSOR_HCT_GRID_API
                if (query.codes.defined())
                    return pm::hct_guided_grid_search(input, target.packed, query.codes.narrow(0, begin, n),
                                                      target.offsets, data, plan.grid, options.ratio);
#endif
                return pm::hct_guided_search(input, target.packed, data.narrow(0, begin, n), options.ratio);
            };
            // Avoid regenerating windows for each 32K slice of a dense image.
            // Keep the original cancellation granularity for stoppable callers.
            const pm::Index batch = query.codes.defined() && !options.execution.cancellation.stop_possible()
                ? 262144 : 32768;
            for (pm::Index begin = 0; begin < count; begin += batch)
            {
                detail::checkCancelled(options.execution);
                const auto n = std::min(batch, count - begin);
                const auto result = transfer(search(begin, n), pm::kCPU);
                append(query, target, forward, result, begin, n, out);
            }
#else
            throw std::runtime_error("Guided HCT requires PlaMatrix with hct_guided.h");
#endif
        }

        void expand(const GuidedResident& a, const GuidedResident& b, Plans& plans, const MatchOptions& options,
                    MatchResult& out)
        {
#ifdef PLAMATRIX_TENSOR_HCT_GRID_API
            const auto n = a.packed.size(0), m = b.packed.size(0);
            const auto limit = options.execution.cancellation.stop_possible() ? 32768 : 262144;
            if (a.codes.defined() && n + m <= limit)
            {
                detail::checkCancelled(options.execution);
                auto& sums = plans[0].cells;
                const auto left = static_cast<pm::Index>(sums.size());
                const auto right = static_cast<pm::Index>(plans[1].cells.size());
                sums.insert(sums.end(), plans[1].cells.begin(), plans[1].cells.end());
                const auto host = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
                const auto data = transfer(pm::from_blob(sums.data(), {left + right, 4}, host), a.packed.device());
                const auto both = transfer(pm::hct_guided_grid_pair(
                    {a.packed, a.codes, a.offsets, data.narrow(0, 0, left), plans[0].grid},
                    {b.packed, b.codes, b.offsets, data.narrow(0, left, right), plans[1].grid}, options.ratio), pm::kCPU);
                append(a, b, true, both.narrow(0, 0, n), 0, n, out);
                append(b, a, false, both.narrow(0, n, m), 0, m, out);
                return;
            }
#endif
            direction(a, b, plans[0], true, options, out);
            direction(b, a, plans[1], false, options, out);
        }

        void filter(const HctFeatures& first, const HctFeatures& second, std::vector<Match>& pairs,
                    pm::Device device, const ExecutionOptions& execution)
        {
            if (pairs.size() <= 7)
            {
                pairs.clear();
                return;
            }
            const auto n = static_cast<pm::Index>(pairs.size());
            std::vector<std::array<float, 2>> xy(2 * pairs.size());
            for (std::size_t i = 0; i < pairs.size(); ++i)
            {
                const auto& p = first.keypoints[pairs[i].first];
                const auto& q = second.keypoints[pairs[i].second];
                xy[i] = {float(p.x), float(p.y)};
                xy[i + pairs.size()] = {float(q.x), float(q.y)};
            }
            const auto points = transfer(pm::from_blob(xy.data(), {2, n, 2},
                pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32)), device);
            const auto selected = transfer(tensor_detail::localFilter(points.select(0, 0), points.select(0, 1),
                std::max(first.width, first.height), std::max(second.width, second.height), execution), pm::kCPU);
            // compact() produces increasing indices, so the output can reuse the input.
            for (pm::Index i = 0; i < selected.numel(); ++i)
                pairs[i] = pairs[selected.data_ptr<pm::Index>()[i]];
            pairs.resize(static_cast<std::size_t>(selected.numel()));
        }
    }

    void preloadGuided(const GuidedHctIndex& image, const pm::Tensor& descriptors,
                       std::span<const std::int64_t> rows, std::span<const std::int64_t> seeds,
                       const ExecutionOptions& execution)
    {
        prepare(image, descriptors.device(), execution, &descriptors, rows, seeds);
    }

    std::vector<GuidedHctResult> matchTensorPairs(std::span<const GuidedHctIndex* const> images,
        std::span<const std::array<std::size_t, 2>> pairs, const MatchOptions& options, std::size_t maxInFlight)
    {
        const auto device = tensor_detail::resolveDevice(options.execution);
        if (!device.is_cpu() && !device.is_cuda())
            throw std::runtime_error("Guided HCT requires a PlaMatrix CPU or CUDA device");
        std::vector<GuidedHctResult> results(pairs.size());
        std::vector<Resident> resident(images.size());
        const auto get = [&](std::size_t i) -> const GuidedLayout&
        {
            if (!resident[i]) resident[i] = prepare(*images[i], device, options.execution);
            return resident[i]->layout;
        };
        struct Work
        {
            std::size_t index, rows;
            std::future<Plans> plans;
        };
        // Workers only read immutable snapshots. Keep all device calls on the
        // submitting thread. Futures join before the referenced storage is freed.
        std::deque<Work> pending;
        std::size_t rowsInFlight = 0;
        const auto finish = [&]
        {
            auto& job = pending.front();
            auto plans = job.plans.get();
            const auto [a, b] = pairs[job.index];
            auto& out = results[job.index].expanded;
            out.execution = tensor_detail::deviceName(device);
            out.execution += resident[a]->codes.defined() ? " (grid prediction, guided hamming, top-2, ratio"
                                                          : " (guided hamming, top-2, ratio";
            out.execution += options.localConsistency ? ", local filter)" : ")";
            expand(*resident[a], *resident[b], plans, options, out);
            detail::checkCancelled(options.execution);
            mergeGuided(out);
            if (options.localConsistency)
                filter(images[a]->detail, images[b]->detail, out.matches, device, options.execution);
            rowsInFlight -= job.rows;
            pending.pop_front();
        };
        // Budget for 24 MiB of queued ranges or smaller cell summaries, except for one oversized pair.
        constexpr std::size_t rowBudget = 1024 * 1024;
        for (std::size_t i = 0; i < pairs.size(); ++i)
        {
            const auto [a, b] = pairs[i];
            const auto& first = *images[a];
            const auto& second = *images[b];
            const auto rows = first.detail.keypoints.size() + second.detail.keypoints.size();
            while (!pending.empty() && (pending.size() >= maxInFlight || rowsInFlight + rows > rowBudget))
                finish();
            auto& result = results[i];
            result.seeds = matchHct(first.seeds, second.seeds, options);
            if (result.seeds.matches.size() < 10 || first.detail.keypoints.empty() || second.detail.keypoints.empty())
            {
                result.expanded.execution = "skipped (insufficient seeds or empty detail)";
                continue;
            }
            const auto& left = get(a);
            const auto& right = get(b);
            // A highly elongated source grid can have more cells than descriptors.
            const auto planRows = std::max(rows, left.used.size() + right.used.size());
            while (!pending.empty() && rowsInFlight + planRows > rowBudget) finish();
            const bool overlap = device.is_cuda() && pairs.size() > 1 && maxInFlight > 1;
            pending.push_back({i, planRows, std::async(overlap ? std::launch::async : std::launch::deferred,
                predict, std::cref(first), std::cref(second), std::cref(left), std::cref(right),
                std::cref(result.seeds), options.execution)});
            rowsInFlight += planRows;
        }
        while (!pending.empty()) finish();
        detail::checkCancelled(options.execution);
        return results;
    }
}
