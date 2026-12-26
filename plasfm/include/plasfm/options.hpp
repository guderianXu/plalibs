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
    /** On the unposed track path, try full shared frame calibration
     * (f, cx, cy, k1-k3, p1-p2) for final BA after adaptive growth.
     * A failed solve retries the last adaptive model with a diagnostic. */
    bool refineSharedIntrinsics = false;
    bool enableBundlePointFilter = false;
    /** Estimate poses and one shared perspective calibration from unposed
     * feature tracks. The input poses are ignored. Requires a connected
     * set of global-shutter frames and enables staged adaptive BA. */
    bool initializeFromTracks = false;
    /** Treat input intrinsics as an approximate initialization on the raw
     * track path. Allow focal adjustment as soon as the seed pair grows. */
    bool refineFocalDuringRegistration = false;
};

} // namespace plasfm
