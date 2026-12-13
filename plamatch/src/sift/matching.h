#pragma once
#include <limits>

#include "plamatch/sift.h"

namespace plamatch::sift_detail
{
    struct Nearest
    {
        std::size_t index = std::numeric_limits<std::size_t>::max();
        double best = std::numeric_limits<double>::infinity();
        double second = std::numeric_limits<double>::infinity();
        void update(std::size_t candidate, double distance)
        {
            if (distance < best)
            {
                second = best;
                best = distance;
                index = candidate;
            }
            else if (distance < second)
            {
                second = distance;
            }
        }
    };

    std::vector<Nearest> search(const SiftFeatures& first, const SiftFeatures& second,
                                const MatchOptions& options, std::vector<Nearest>& reverse);
} // namespace plamatch::sift_detail
