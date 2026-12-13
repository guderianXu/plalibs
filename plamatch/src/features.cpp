#include <cmath>
#include <map>
#include <stdexcept>

#include "common.h"

namespace plamatch
{
    std::vector<std::size_t> detail::uniqueDetectorIndices(std::span<const Keypoint> first,
                                                           std::span<const Keypoint> second,
                                                           std::span<const Match> matches)
    {
        std::map<std::pair<std::size_t, std::size_t>, std::size_t> winners;
        std::vector<bool> keep(matches.size(), false);
        for (std::size_t i = 0; i < matches.size(); ++i)
        {
            const auto& match = matches[i];
            if (match.first >= first.size() || match.second >= second.size() ||
                match.firstDescriptor >= first.size() || match.secondDescriptor >= second.size() ||
                first[match.first].detectorId != first[match.firstDescriptor].detectorId ||
                second[match.second].detectorId != second[match.secondDescriptor].detectorId ||
                !std::isfinite(match.distance) || match.distance < 0)
                throw std::invalid_argument("invalid match identity or distance");

            const auto key = std::pair{first[match.first].detectorId, second[match.second].detectorId};
            const auto [it, inserted] = winners.emplace(key, i);
            auto& winner = it->second;
            if (!inserted && matches[winner].distance <= match.distance)
                continue;
            keep[winner] = false;
            winner = i;
            keep[i] = true;
        }
        std::vector<std::size_t> result;
        result.reserve(winners.size());
        for (std::size_t i = 0; i < matches.size(); ++i)
            if (keep[i])
                result.push_back(i);
        return result;
    }

    std::vector<Match> uniqueDetectorMatches(std::span<const Keypoint> first,
                                             std::span<const Keypoint> second,
                                             std::span<const Match> matches)
    {
        const auto indices = detail::uniqueDetectorIndices(first, second, matches);
        std::vector<Match> result;
        result.reserve(indices.size());
        for (auto i : indices)
            result.push_back(matches[i]);
        return result;
    }
} // namespace plamatch
