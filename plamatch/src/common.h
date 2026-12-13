#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>

#include "plamatch/features.h"

namespace plamatch::detail
{
    std::vector<std::size_t> uniqueDetectorIndices(std::span<const Keypoint> first,
                                                   std::span<const Keypoint> second,
                                                   std::span<const Match> matches);

    inline void checkCancelled(const ExecutionOptions& options)
    {
        if (options.cancellation.stop_requested())
        {
            throw std::runtime_error("PlaMatch operation cancelled");
        }
    }

    inline void validateRatio(float ratio)
    {
        if (!std::isfinite(ratio) || ratio <= 0.0F || ratio >= 1.0F)
        {
            throw std::invalid_argument("ratio must be finite and strictly between 0 and 1");
        }
    }

    inline std::size_t checkedProduct(std::size_t first, std::size_t second)
    {
        if (second != 0 && first > std::numeric_limits<std::size_t>::max() / second)
        {
            throw std::runtime_error("image/storage dimensions overflow");
        }
        return first * second;
    }
} // namespace plamatch::detail
