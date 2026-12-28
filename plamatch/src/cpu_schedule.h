#pragma once

#include <cstddef>
#include <cstdint>
#include <stop_token>

#include "gaussian_cache.h"

namespace plamatch::detail
{
    // An empty team preserves the generic row dispatcher.
    struct CpuTeam
    {
        std::size_t limit = 32;
        CacheDomains domains;
        std::uintptr_t mask = 0;
    };

    // Shared admission for CPU feature extraction. The pyramid and all row
    // callbacks are destroyed before this object releases its share.
    class CpuExtractionJob
    {
    public:
        CpuExtractionJob(std::size_t width, std::size_t height, int downscale, std::stop_token stop);
        ~CpuExtractionJob();
        CpuExtractionJob(const CpuExtractionJob&) = delete;
        CpuExtractionJob& operator=(const CpuExtractionJob&) = delete;
        CpuTeam team() const;

    private:
        CacheDomains domains_;
        std::size_t lane_ = 0, cost_ = 0;
    };

    bool dispatchCpuRows(CpuTeam team, std::size_t count, const void* context,
                         void (*call)(const void*, std::size_t));
} // namespace plamatch::detail
