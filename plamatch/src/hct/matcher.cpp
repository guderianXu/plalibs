#include <algorithm>
#include <mutex>

#include "../common.h"
#include "../parallel_rows.h"
#include "index.h"
#include "guided_internal.h"
#if defined(PLAMATCH_HAS_PLAMATRIX)
#include "../compute/tensor_features.h"
#include "../compute/tensor_transfer.h"
#endif

namespace plamatch
{
    struct HctIndex::Impl
    {
        HctFeatures features;
        std::array<std::vector<std::size_t>, 2> rows;
        mutable std::array<std::unique_ptr<hct_detail::Tree>, 2> trees;
        mutable std::array<std::once_flag, 2> treeInit;
        std::uint32_t seed = 0;
#if defined(PLAMATCH_HAS_PLAMATRIX)
        mutable tensor_detail::HctDeviceCache cache;
        mutable hct_detail::GuidedCache guided;
#endif
    };

    HctIndex::HctIndex(HctFeatures features, std::uint32_t seed) : _impl(std::make_unique<Impl>())
    {
        features.validate();
        _impl->features = std::move(features);
        _impl->seed = seed;
        for (std::size_t row = 0; row < _impl->features.keypoints.size(); ++row)
        {
            _impl->rows[_impl->features.keypoints[row].polarity > 0].push_back(row);
        }
    }
    HctIndex::~HctIndex() = default;
    HctIndex::HctIndex(HctIndex&&) noexcept = default;
    HctIndex& HctIndex::operator=(HctIndex&&) noexcept = default;

    const HctFeatures& HctIndex::features() const
    {
        if (!_impl)
        {
            throw std::logic_error("moved-from HctIndex");
        }
        return _impl->features;
    }

    void HctIndex::clearDeviceCache() const
    {
        if (!_impl)
            throw std::logic_error("moved-from HctIndex");
#if defined(PLAMATCH_HAS_PLAMATRIX)
        std::scoped_lock lock(_impl->cache.mutex, _impl->guided.mutex);
        _impl->cache.input.reset();
        _impl->guided.input.reset();
#endif
    }

#if defined(PLAMATCH_HAS_PLAMATRIX)
    void hct_detail::GuidedAccess::preloadSeeds(const GuidedHctIndex& image, const plamatrix::Tensor& descriptors,
                                                 const ExecutionOptions& execution)
    {
        namespace pm = plamatrix;
        using tensor_detail::transfer;
        // Only called during extraction, before the index becomes visible.
        auto& index = *image.seeds._impl;
        const auto& points = index.features.keypoints;
        const auto n = static_cast<pm::Index>(points.size());
        const auto device = descriptors.device();
        const auto host = pm::TensorOptions().device(pm::kCPU);
        std::vector<std::array<float, 2>> xy(n);
        std::vector<pm::Index> meta(3 * n);
        for (pm::Index i = 0; i < n; ++i)
        {
            const auto& p = points[i];
            xy[i] = {float(p.x), float(p.y)};
            meta[i] = static_cast<pm::Index>(p.detectorId);
            meta[n + i] = static_cast<pm::Index>(p.sourceId);
            meta[2 * n + i] = i;
        }
        auto ready = std::make_shared<tensor_detail::HctDeviceInput>();
        ready->xy = transfer(pm::from_blob(xy.data(), {n, 2}, host.dtype(pm::kFloat32)), device);
        const auto ids = transfer(pm::from_blob(meta.data(), {3, n}, host.dtype(pm::kInt64)), device);
        ready->detector = ids.select(0, 0);
        ready->source = ids.select(0, 1);
        // MLDB extraction partitions polarities and selection preserves the order.
        const auto split = static_cast<pm::Index>(index.rows[0].size());
        for (int group = 0; group < 2; ++group)
        {
            const auto begin = group ? split : 0, count = group ? n - split : split;
            ready->rows[group] = ids.select(0, 2).narrow(0, begin, count);
            if (count >= 2) ready->descriptors[group] = descriptors.narrow(0, begin, count);
        }
        detail::checkCancelled(execution);
        index.cache.input = std::move(ready);
        ++index.cache.uploads;
    }

    hct_detail::GuidedCache& hct_detail::GuidedAccess::cache(const GuidedHctIndex& image)
    {
        if (!image.seeds._impl) throw std::logic_error("moved-from GuidedHctIndex");
        return image.seeds._impl->guided;
    }
#endif

    void GuidedHctIndex::clearDeviceCache() const { seeds.clearDeviceCache(); }

    std::size_t GuidedHctIndex::detailDeviceBuildCount() const
    {
#if defined(PLAMATCH_HAS_PLAMATRIX)
        auto& cache = hct_detail::GuidedAccess::cache(*this);
        std::lock_guard lock(cache.mutex);
        return cache.builds;
#else
        return 0;
#endif
    }

    std::size_t HctIndex::deviceUploadCount() const
    {
        if (!_impl)
            throw std::logic_error("moved-from HctIndex");
#if defined(PLAMATCH_HAS_PLAMATRIX)
        std::lock_guard lock(_impl->cache.mutex);
        return _impl->cache.uploads;
#else
        return 0;
#endif
    }

    struct GuidedHctBuilder::State
    {
        hct_detail::BatchRandom random;
    };

    GuidedHctBuilder::GuidedHctBuilder() : state_(std::make_unique<State>()) {}
    GuidedHctBuilder::~GuidedHctBuilder() = default;

    GuidedHctIndex GuidedHctBuilder::extract(const GrayImage& image, const GuidedHctOptions& options)
    {
        auto result = hct_detail::extractLevels(image, options);
        // Tensor seed matching uses exact Hamming top-2. Do not construct two
        // unused CPU forests or advance the CPU batch's random stream.
        if (options.execution != Execution::Cpu) return result;
        auto& index = *result.seeds._impl;
        auto random = state_->random;
        const ExecutionOptions execution{Execution::Cpu, options.cancellation};
        for (std::size_t group = 0; group < index.rows.size(); ++group)
        {
            if (index.rows[group].size() < 2)
                continue;
            std::call_once(index.treeInit[group], [&]
            {
                index.trees[group] = std::make_unique<hct_detail::Tree>(
                    index.features.descriptors, index.rows[group], 0U, &random, execution);
            });
        }
        detail::checkCancelled(execution);
        state_->random = random;
        return result;
    }

    MatchResult matchHct(const HctIndex& first, const HctIndex& second, const MatchOptions& options)
    {
        detail::checkCancelled(options.execution);
        detail::validateRatio(options.ratio);
        if (options.execution.execution != Execution::Cpu)
        {
#if defined(PLAMATCH_HAS_PLAMATRIX)
            const auto& a = first.features();
            const auto& b = second.features();
            return tensor_detail::matchHct(a, b, options, first._impl->cache, second._impl->cache);
#else
            throw std::runtime_error("PlaMatrix integration was not built: enable PLAMATCH_WITH_PLAMATRIX");
#endif
        }
        MatchResult result;
        const auto& a = first.features();
        const auto& b = second.features();
        // Build independent polarity indices concurrently. Each forest retains
        // its own seed and depth-first construction order. A self-match shares
        // both trees, and call_once also protects concurrent callers.
        const auto prepare = [&](const HctIndex::Impl& target, std::size_t group)
        {
            std::call_once(target.treeInit[group], [&]
            {
                target.trees[group] = std::make_unique<hct_detail::Tree>(target.features.descriptors,
                    target.rows[group], target.seed + static_cast<std::uint32_t>(group), nullptr, options.execution);
            });
        };
        const std::size_t jobs = &first == &second ? 2 : 4;
        const auto work = (a.keypoints.size() + b.keypoints.size()) / 1024;
        const auto workers = work < 2 ? 1 : std::max<std::size_t>(1, std::min<std::size_t>(
            {jobs, std::thread::hardware_concurrency(), work}));
        detail::parallelRows(jobs, workers, [&](std::size_t, std::size_t begin, std::size_t end)
        {
            for (auto i = begin; i < end; ++i)
            {
                const auto group = i % 2;
                if (first._impl->rows[group].size() >= 2 && second._impl->rows[group].size() >= 2)
                    prepare(i < 2 ? *first._impl : *second._impl, group);
            }
        });
        std::vector<Match> directional;
        const auto append =
            [&](const HctIndex::Impl& query, const HctIndex::Impl& target, std::size_t group, bool forward)
        {
            const auto& qrows = query.rows[group];
            const auto& trows = target.rows[group];
            if (qrows.size() < 2 || trows.size() < 2)
            {
                return;
            }
            const auto nearest = target.trees[group]->search(query.features.descriptors, qrows, options.execution);

            // Count collisions across all partitions, then emit in the original query order.
            std::vector<std::size_t> target_count(trows.size(), 0);
            for (const auto& pair : nearest)
            {
                if (pair.secondDistance != 999 &&
                    static_cast<float>(pair.firstDistance) < options.ratio * pair.secondDistance)
                {
                    ++target_count[pair.first];
                }
            }
            for (std::size_t i = 0; i < qrows.size(); ++i)
            {
                const auto& pair = nearest[i];
                if (pair.secondDistance == 999 ||
                    !(static_cast<float>(pair.firstDistance) < options.ratio * pair.secondDistance) ||
                    target_count[pair.first] != 1)
                {
                    continue;
                }
                const auto left = forward ? qrows[i] : trows[pair.first];
                const auto right = forward ? trows[pair.first] : qrows[i];
                directional.push_back({a.keypoints[left].sourceId, b.keypoints[right].sourceId,
                                       double(pair.firstDistance), left, right,
                                       double(pair.firstDistance) / pair.secondDistance});
            }
        };
        for (std::size_t group = 0; group < 2; ++group)
        {
            append(*first._impl, *second._impl, group, true);
            append(*second._impl, *first._impl, group, false);
        }
        result.directionalCount = directional.size();
        result.matches = uniqueDetectorMatches(a.keypoints, b.keypoints, directional);
        std::sort(result.matches.begin(),
                  result.matches.end(),
                  [](const Match& lhs, const Match& rhs)
                  { return std::pair{lhs.first, lhs.second} < std::pair{rhs.first, rhs.second}; });
        result.beforeLocalFilter = result.matches.size();
        if (options.localConsistency)
        {
            result.matches = hct_detail::filterLocal(a, b, result.matches, options.execution);
        }
        return result;
    }
} // namespace plamatch
