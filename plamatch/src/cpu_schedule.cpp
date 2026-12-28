#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <exception>
#include <list>
#include <mutex>
#include <stdexcept>

#include "common.h"
#include "cpu_features.h"
#include "cpu_schedule.h"

#if defined(_WIN32) && defined(PLAMATCH_X86_SIMD) && !defined(PLAMATCH_DISABLE_X3D_SCHEDULING)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace plamatch::detail
{
    namespace
    {
        constexpr std::size_t capacity = 8;

        struct Admission
        {
            std::mutex mutex;
            std::condition_variable_any ready;
            std::list<const CpuExtractionJob*> waiting;
            std::array<std::size_t, 2> load{}, active{};
        };

        Admission& admission()
        {
            static Admission state;
            return state;
        }

        std::size_t imageCost(std::size_t w, std::size_t h, int downscale, std::size_t smallerCache)
        {
            const auto scaled = [=](std::size_t n)
            {
                return downscale ? (n - 1) / downscale + 1 : 2 * n - 1;
            };
            const auto pixels = checkedProduct(scaled(w), scaled(h));
            // About four float planes per input pixel survive across octaves.
            // Once two such pyramids fill the smaller L3, give each CCD one
            // image. Smaller inputs can overlap selection for two or four.
            constexpr auto bytesPerPixel = 4 * sizeof(float);
            const auto halfCache = smallerCache / (2 * bytesPerPixel);
            if (pixels >= halfCache) return 4;
            if (pixels >= halfCache / 2) return 2;
            return 1;
        }

#if defined(_WIN32) && defined(PLAMATCH_X86_SIMD) && !defined(PLAMATCH_DISABLE_X3D_SCHEDULING)
        // Each private Windows pool can serve several images on one L3 domain.
        // Threads are created lazily and can retire when idle.
        struct DomainPool
        {
            PTP_POOL pool = CreateThreadpool(nullptr);
            TP_CALLBACK_ENVIRON environment{};

            explicit DomainPool(std::size_t threads)
            {
                InitializeThreadpoolEnvironment(&environment);
                if (pool)
                {
                    SetThreadpoolThreadMaximum(pool, static_cast<DWORD>(threads));
                    SetThreadpoolCallbackPool(&environment, pool);
                }
            }
            ~DomainPool()
            {
                DestroyThreadpoolEnvironment(&environment);
                if (pool) CloseThreadpool(pool);
            }
        };

        struct Stripes
        {
            const void* context;
            void (*call)(const void*, std::size_t);
            std::size_t count;
            std::atomic<std::size_t> next{1};
            std::atomic_flag failed{};
            std::exception_ptr error{};

            void run(std::size_t w) noexcept
            {
                try
                {
                    for (; w < count; w = next.fetch_add(1, std::memory_order_relaxed))
                        call(context, w);
                }
                catch (...)
                {
                    if (!failed.test_and_set()) error = std::current_exception();
                }
            }
        };

        struct Work
        {
            Stripes& stripes;
            GaussianCachePolicy placement;
            PTP_WORK work = nullptr;

            static void CALLBACK invoke(PTP_CALLBACK_INSTANCE, void* context, PTP_WORK)
            {
                const auto& item = *static_cast<Work*>(context);
                auto& batch = item.stripes;
                const auto index = batch.next.fetch_add(1, std::memory_order_relaxed);
                if (index >= batch.count) return;
                const GaussianWorkerScope scope(item.placement);
                batch.run(index);
            }

            ~Work()
            {
                if (work) CloseThreadpoolWork(work);
            }
        };
#endif
    } // namespace

    CpuExtractionJob::CpuExtractionJob(std::size_t width, std::size_t height, int downscale, std::stop_token stop)
        : domains_(availableCacheDomains())
    {
        if (!domains_.preferred) return;
        cost_ = imageCost(width, height, downscale, domains_.smallBytes);
        auto& state = admission();
        std::unique_lock lock(state.mutex);
        const auto fits = [&] { return state.load[0] + state.load[1] + cost_ <= capacity; };
        if (!state.waiting.empty() || !fits())
        {
            // FIFO prevents a stream of thumbnails from starving a large image.
            const auto ticket = state.waiting.insert(state.waiting.end(), this);
            try
            {
                state.ready.wait(lock, stop, [&] { return state.waiting.front() == this && fits(); });
            }
            catch (...)
            {
                state.waiting.erase(ticket);
                state.ready.notify_all();
                throw;
            }
            state.waiting.erase(ticket);
            state.ready.notify_all();
        }
        if (stop.stop_requested()) throw std::runtime_error("PlaMatch operation cancelled");
        lane_ = state.load[0] <= state.load[1] ? 0 : 1;
        state.load[lane_] += cost_;
        ++state.active[lane_];
    }

    CpuExtractionJob::~CpuExtractionJob()
    {
        if (!cost_) return;
        auto& state = admission();
        std::lock_guard lock(state.mutex);
        state.load[lane_] -= cost_;
        --state.active[lane_];
        if (!state.waiting.empty()) state.ready.notify_all();
    }

    CpuTeam CpuExtractionJob::team() const
    {
        CpuTeam result;
        if (!cost_) return result;
        result.domains = domains_;
        auto& state = admission();
        std::lock_guard lock(state.mutex);
        if (state.active[0] + state.active[1] > 1)
        {
            result.mask = lane_ ? domains_.other : domains_.preferred;
            result.limit = std::max<std::size_t>(1, std::popcount(result.mask) / state.active[lane_]);
        }
        return result;
    }

    bool dispatchCpuRows(CpuTeam team, std::size_t count, const void* context,
                         void (*call)(const void*, std::size_t))
    {
#if defined(_WIN32) && defined(PLAMATCH_X86_SIMD) && !defined(PLAMATCH_DISABLE_X3D_SCHEDULING)
        const auto& d = team.domains;
        const auto system = d.preferred | d.other;
        static DomainPool pools[]{DomainPool(std::popcount(d.preferred)), DomainPool(std::popcount(d.other))};
        Stripes batch{context, call, count};
        Work groups[]{{batch, {false, d.preferred, system}}, {batch, {false, d.other, system}}};
        const auto n = count - 1;
        const auto first = team.mask ? (team.mask == d.preferred ? n : 0) : (n + 1) / 2;
        const std::size_t sizes[]{first, n - first};
        // Create both callback objects before submitting anything. Allocation
        // failure can then fall back without running any stripe twice.
        for (int i = 0; i < 2; ++i)
        {
            if (!sizes[i]) continue;
            if (!pools[i].pool) return false;
            groups[i].work = CreateThreadpoolWork(Work::invoke, &groups[i], &pools[i].environment);
            if (!groups[i].work) return false;
        }
        for (int i = 0; i < 2; ++i)
            for (std::size_t nwork = 0; nwork < sizes[i]; ++nwork)
                SubmitThreadpoolWork(groups[i].work);
        batch.run(0);
        for (auto& group : groups)
            if (group.work) WaitForThreadpoolWorkCallbacks(group.work, FALSE);
        if (batch.error) std::rethrow_exception(batch.error);
        return true;
#else
        (void)team;
        (void)count;
        (void)context;
        (void)call;
        return false;
#endif
    }
} // namespace plamatch::detail
