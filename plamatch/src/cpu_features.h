#pragma once

// Keep the default target portable. Dispatch only when both CPU and OS support
// the register state required by the specialised kernels.
#if !defined(PLAMATCH_DISABLE_X86_SIMD) && !defined(_M_ARM64EC) && \
    ((defined(_M_X64) && defined(_MSC_VER)) || (defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))))
#define PLAMATCH_X86_SIMD 1
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define PLAMATCH_AVX512 __declspec(noinline)
#define PLAMATCH_AVX512_INLINE __forceinline
#define PLAMATCH_VPOPCNT __declspec(noinline)
#else
#define PLAMATCH_AVX512 __attribute__((target("avx512f"), noinline))
#define PLAMATCH_AVX512_INLINE __attribute__((target("avx512f"), always_inline)) inline
#define PLAMATCH_VPOPCNT __attribute__((target("avx512f,avx512vpopcntdq"), noinline))
#endif

namespace plamatch::detail
{
    struct CpuFeatures
    {
        bool avx512 = false;
        bool vectorPopcount = false;
    };

    inline CpuFeatures cpuFeatures()
    {
        static const auto features = []() -> CpuFeatures
        {
#if defined(_MSC_VER) && !defined(__clang__)
            int regs[4];
            __cpuid(regs, 0);
            if (regs[0] < 7) return {};
            __cpuidex(regs, 1, 0);
            constexpr int osxsaveAvx = (1 << 27) | (1 << 28);
            if ((regs[2] & osxsaveAvx) != osxsaveAvx || (_xgetbv(0) & 0xe6) != 0xe6) return {};
            __cpuidex(regs, 7, 0);
            const bool avx512 = (regs[1] & (1 << 16)) != 0;
            return {avx512, avx512 && (regs[2] & (1 << 14)) != 0};
#else
            const bool avx512 = __builtin_cpu_supports("avx512f");
            return {avx512, avx512 && __builtin_cpu_supports("avx512vpopcntdq")};
#endif
        }();
        return features;
    }
} // namespace plamatch::detail
#endif
