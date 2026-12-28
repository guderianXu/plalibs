#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <future>
#include <thread>
#include <vector>

#include "cpu_schedule.h"

namespace plamatch::detail
{
    inline std::size_t searchWorkers(std::size_t rows, std::size_t checks)
    {
        const auto grain = std::max<std::size_t>(16, 65536 / std::max<std::size_t>(checks, 1));
        return std::max<std::size_t>(1, std::min<std::size_t>({8, std::thread::hardware_concurrency(), rows / grain}));
    }

    // Contiguous, ordered partitions keep reductions deterministic on ties.
    template<class F>
    void parallelRows(std::size_t rows, std::size_t count, const F& run)
    {
#if defined(_WIN32) && defined(__SANITIZE_ADDRESS__)
        // Windows can terminate pool threads while the sanitizer is still
        // releasing their heap metadata. Join the actual threads, including
        // when the caller throws. Each worker owns its exception slot.
        std::vector<std::exception_ptr> errors(count);
        std::vector<std::jthread> threads;
        for (std::size_t w = 1; w < count; ++w)
            threads.emplace_back([&, w]
            {
                try { run(w, rows * w / count, rows * (w + 1) / count); }
                catch (...) { errors[w] = std::current_exception(); }
            });
        run(0, 0, rows / count);
        threads.clear();
        for (const auto& error : errors)
            if (error) std::rethrow_exception(error);
#else
        std::vector<std::future<void>> tasks;
        for (std::size_t w = 1; w < count; ++w)
            tasks.push_back(std::async(std::launch::async, run, w, rows * w / count, rows * (w + 1) / count));
        run(0, 0, rows / count);
        for (auto& task : tasks)
            task.get();
#endif
    }

    template<class F>
    void parallelCpuRows(CpuTeam team, std::size_t rows, std::size_t count, const F& run)
    {
        if (count < 2) return run(0, 0, rows);
        if (team.domains.preferred)
        {
#if defined(_WIN32) && defined(__SANITIZE_ADDRESS__)
            // Keep the CCD assignment when using joined workers instead of
            // the process-lifetime Windows thread pools.
            return parallelRows(rows, count, [&](std::size_t w, std::size_t begin, std::size_t end)
            {
                const auto& d = team.domains;
                const auto mask = team.mask ? team.mask : (w <= count / 2 ? d.preferred : d.other);
                const GaussianWorkerScope placement({false, w ? mask : 0, d.preferred | d.other});
                run(w, begin, end);
            });
#else
            const auto stripe = [&](std::size_t w) { run(w, rows * w / count, rows * (w + 1) / count); };
            if (dispatchCpuRows(team, count, &stripe, [](const void* p, std::size_t w)
                { (*static_cast<const decltype(stripe)*>(p))(w); }))
                return;
#endif
        }
        parallelRows(rows, count, run);
    }
} // namespace plamatch::detail
