#include <algorithm>
#include <mutex>

#include "../common.h"
#include "index.h"
#if defined(PLAMATCH_HAS_PLAMATRIX)
#include "../compute/tensor_features.h"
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
        std::lock_guard lock(_impl->cache.mutex);
        _impl->cache.input.reset();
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
            std::call_once(target.treeInit[group],
                           [&]
                           {
                               target.trees[group] = std::make_unique<hct_detail::Tree>(
                                   target.features.descriptors, trows, target.seed + static_cast<std::uint32_t>(group));
                           });
            std::vector<hct_detail::NearestTwo> nearest(qrows.size());

            std::vector<std::size_t> target_count(trows.size(), 0);
            for (std::size_t i = 0; i < qrows.size(); ++i)
            {
                detail::checkCancelled(options.execution);
                auto& pair = nearest[i];
                pair = target.trees[group]->query(query.features.descriptors[qrows[i]]);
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
