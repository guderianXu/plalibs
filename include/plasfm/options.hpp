#pragma once

#include <cstddef>
#include <cstdint>

namespace plasfm
{

enum class NumericBackend
{
    Automatic,
    Cpu,
};

struct Options
{
    std::uint64_t randomSeed = 0;
    std::size_t threadCount = 1;
    bool deterministic = true;
    NumericBackend numericBackend = NumericBackend::Automatic;
};

} // namespace plasfm
