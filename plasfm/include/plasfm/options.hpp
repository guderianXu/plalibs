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
    int bundleMaxIterations = 20;
    bool refineCameraPose = true;
    bool refineSharedIntrinsics = false;
    bool enableBundlePointFilter = false;
};

} // namespace plasfm
