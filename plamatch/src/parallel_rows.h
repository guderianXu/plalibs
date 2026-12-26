#pragma once

#include <algorithm>
#include <cstddef>
#include <future>
#include <thread>
#include <vector>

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
        std::vector<std::future<void>> tasks;
        for (std::size_t w = 1; w < count; ++w)
            tasks.push_back(std::async(std::launch::async, run, w, rows * w / count, rows * (w + 1) / count));
        run(0, 0, rows / count);
        for (auto& task : tasks)
            task.get();
    }
} // namespace plamatch::detail
