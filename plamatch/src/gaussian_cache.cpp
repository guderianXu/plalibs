#include <algorithm>
#include <array>
#include <bit>

#include "cpu_features.h"
#include "gaussian_cache.h"

#if defined(_WIN32) && defined(PLAMATCH_X86_SIMD)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace plamatch::detail
{
    namespace
    {
        constexpr std::size_t MiB = 1024 * 1024;

#if defined(_WIN32) && defined(PLAMATCH_X86_SIMD)
        CacheDomains readDomains()
        {
            // Restrict the placement policy to two equally populated, asymmetric L3 domains.
            if (GetActiveProcessorGroupCount() != 1) return {};
            std::array<SYSTEM_LOGICAL_PROCESSOR_INFORMATION, 320> info{};
            DWORD bytes = sizeof(info);
            if (!GetLogicalProcessorInformation(info.data(), &bytes)) return {};
            CacheDomains result;
            for (std::size_t i = 0; i < bytes / sizeof(info[0]); ++i)
            {
                const auto& entry = info[i];
                if (entry.Relationship != RelationCache || entry.Cache.Level != 3 || entry.Cache.Type != CacheUnified)
                    continue;
                if (result.other) return {};
                result.smallBytes = entry.Cache.Size;
                result.other = entry.ProcessorMask;
                if (result.smallBytes > result.largeBytes)
                {
                    std::swap(result.largeBytes, result.smallBytes);
                    std::swap(result.preferred, result.other);
                }
            }
            if (result.largeBytes < 2 * result.smallBytes || !result.smallBytes || (result.preferred & result.other) ||
                std::popcount(result.preferred) != std::popcount(result.other))
                return {};
            return result;
        }

        const CacheDomains& cacheDomains()
        {
            static const auto domains = readDomains();
            return domains;
        }

#ifndef PLAMATCH_DISABLE_X3D_SCHEDULING
        // CPU sets were added after group affinity. If the OS cannot report
        // them, leave placement entirely to the scheduler.
        using QuerySets = BOOL(WINAPI*)(HANDLE, PULONG, ULONG, PULONG);
        bool unrestricted(HANDLE object, QuerySets query)
        {
            ULONG count = 0;
            return query && query(object, nullptr, 0, &count) && count == 0;
        }
#endif
#endif
    } // namespace

    CacheDomains availableCacheDomains()
    {
#if defined(_WIN32) && defined(PLAMATCH_X86_SIMD) && !defined(PLAMATCH_DISABLE_X3D_SCHEDULING)
        const auto& domains = cacheDomains();
        if (!domains.preferred) return {};
        DWORD_PTR allowed = 0, system = 0;
        GROUP_AFFINITY current{};
        const auto process = GetCurrentProcess();
        const auto thread = GetCurrentThread();
        static const auto processSets = std::bit_cast<QuerySets>(
            GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetProcessDefaultCpuSets"));
        static const auto threadSets = std::bit_cast<QuerySets>(
            GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetThreadSelectedCpuSets"));
        if (GetProcessAffinityMask(process, &allowed, &system) && allowed == system &&
            system == (domains.preferred | domains.other) && GetThreadGroupAffinity(thread, &current) &&
            !current.Group && current.Mask == system && unrestricted(process, processSets) && unrestricted(thread, threadSets))
            return domains;
#endif
        return {};
    }

    GaussianCachePolicy gaussianCachePolicy(std::size_t outputBytes, std::uintptr_t assigned)
    {
        GaussianCachePolicy policy;
        policy.stream = outputBytes >= 32 * MiB;
#if defined(_WIN32) && defined(PLAMATCH_X86_SIMD)
        if (outputBytes < 4 * MiB) return policy;
        const auto& domains = cacheDomains();
        if (!domains.preferred) return policy;

        DWORD_PTR allowed = 0, system = 0;
        if (!GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system)) return policy;
        const auto cache = (assigned ? assigned : allowed) & domains.preferred ? domains.largeBytes : domains.smallBytes;
        // Leave room for the source plane, the convolution rings and the next layer.
        policy.stream = outputBytes >= std::clamp<std::size_t>(cache * 3 / 8, 12 * MiB, 64 * MiB);
#ifndef PLAMATCH_DISABLE_X3D_SCHEDULING
        if (!assigned && !policy.stream && outputBytes >= domains.largeBytes / 16 && availableCacheDomains().preferred)
        {
            policy.workerMask = domains.preferred;
            policy.systemMask = system;
        }
#endif
#else
        (void)assigned;
#endif
        return policy;
    }

    GaussianWorkerScope::GaussianWorkerScope(GaussianCachePolicy policy) noexcept
    {
#if defined(_WIN32) && defined(PLAMATCH_X86_SIMD) && !defined(PLAMATCH_DISABLE_X3D_SCHEDULING)
        if (!policy.workerMask) return;
        static const auto getSets = std::bit_cast<QuerySets>(
            GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetThreadSelectedCpuSets"));
        GROUP_AFFINITY current{};
        const auto thread = GetCurrentThread();
        if (GetThreadGroupAffinity(thread, &current) && !current.Group && current.Mask == policy.systemMask &&
            unrestricted(thread, getSets))
            previous_ = SetThreadAffinityMask(thread, policy.workerMask);
#else
        (void)policy;
#endif
    }

    GaussianWorkerScope::~GaussianWorkerScope()
    {
#if defined(_WIN32) && defined(PLAMATCH_X86_SIMD) && !defined(PLAMATCH_DISABLE_X3D_SCHEDULING)
        if (previous_) SetThreadAffinityMask(GetCurrentThread(), previous_);
#endif
    }
} // namespace plamatch::detail
