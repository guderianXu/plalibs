#include <cmath>

#include "../common.h"
#include "matching.h"
#if defined(PLAMATCH_HAS_PLAMATRIX)
#include "../compute/tensor_features.h"
#endif

namespace plamatch
{
    MatchResult matchSift(const SiftFeatures& first, const SiftFeatures& second, const MatchOptions& options)
    {
        detail::checkCancelled(options.execution);
        detail::validateRatio(options.ratio);
        if (options.siftChecks == 1 || (options.siftChecks && options.execution.execution != Execution::Cpu))
            throw std::invalid_argument("siftChecks requires CPU and at least two candidates, or 0 for exact search");
        first.validate();
        second.validate();
        if (first.rootSift != second.rootSift)
        {
            throw std::invalid_argument("SIFT and RootSIFT descriptors are incompatible");
        }
        if (options.execution.execution != Execution::Cpu)
        {
#if defined(PLAMATCH_HAS_PLAMATRIX)
            return tensor_detail::matchSift(first, second, options);
#else
            throw std::runtime_error("PlaMatrix integration was not built: enable PLAMATCH_WITH_PLAMATRIX");
#endif
        }
        MatchResult result;
        std::vector<sift_detail::Nearest> reverse(options.mutual ? second.descriptors.size() : 0);
        if (options.siftChecks && (options.siftChecks < second.descriptors.size() ||
                                  (options.mutual && options.siftChecks < first.descriptors.size())))
            result.execution = "cpu (SIFT approximate kd-tree, checks=" + std::to_string(options.siftChecks) + ")";
        const auto forward = sift_detail::search(first, second, options, reverse);
        const double ratio_squared = double(options.ratio) * options.ratio;
        const auto passes = [&](const sift_detail::Nearest& pair)
        { return std::isfinite(pair.second) && pair.best < ratio_squared * pair.second; };
        for (std::size_t i = 0; i < forward.size(); ++i)
        {
            const auto& pair = forward[i];
            if (!passes(pair))
            {
                continue;
            }
            ++result.directionalCount;
            if (options.mutual && (reverse[pair.index].index != i || !passes(reverse[pair.index])))
            {
                continue;
            }
            result.matches.push_back({i, pair.index, std::sqrt(pair.best), i, pair.index,
                                      std::sqrt(pair.best / pair.second)});
        }
        result.beforeLocalFilter = result.matches.size();
        return result;
    }
} // namespace plamatch
