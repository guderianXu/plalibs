#pragma once

#include <cstddef>
#include <cstdint>

namespace plamatch::detail
{
    struct CacheDomains
    {
        std::size_t largeBytes = 0, smallBytes = 0;
        std::uintptr_t preferred = 0, other = 0;
    };

    // Empty on unsupported topologies, affinity restrictions and explicit CPU sets.
    CacheDomains availableCacheDomains();

    struct GaussianCachePolicy
    {
        bool stream = false;
        std::uintptr_t workerMask = 0;
        std::uintptr_t systemMask = 0;
    };

    GaussianCachePolicy gaussianCachePolicy(std::size_t outputBytes, std::uintptr_t assigned = 0);

    // Only used on auxiliary CPU workers. Never widen a caller's affinity.
    class GaussianWorkerScope
    {
    public:
        explicit GaussianWorkerScope(GaussianCachePolicy policy) noexcept;
        ~GaussianWorkerScope();
        GaussianWorkerScope(const GaussianWorkerScope&) = delete;
        GaussianWorkerScope& operator=(const GaussianWorkerScope&) = delete;

    private:
        std::uintptr_t previous_ = 0;
    };
} // namespace plamatch::detail
