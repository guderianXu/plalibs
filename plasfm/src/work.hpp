#pragma once

#include "plasfm/result.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace plasfm::detail
{
// Numerical routines run synchronously. Scope the counters to one invocation,
// including nested run() calls, without exposing mutable state in user callbacks.
using Clock = std::chrono::steady_clock;
using Counter = StageWork AttemptWork::*;
class WorkTimer;

struct AttemptTimer
{
    inline static thread_local AttemptTimer* active = nullptr;
    AttemptWork work;
    Counter bundle = &AttemptWork::finalBundle;
    WorkTimer* running = nullptr;
    Clock::time_point start = Clock::now();
    Clock::duration nested{};
    AttemptTimer* previous = std::exchange(active, this);

    explicit AttemptTimer(bool retry = false) { work.retry = retry; }
    AttemptTimer(const AttemptTimer&) = delete;
    ~AttemptTimer()
    {
        active = previous;
        if (previous)
            previous->nested += Clock::now() - start;
    }

    void finish(Result& result)
    {
        work.elapsedSeconds = std::chrono::duration<double>(Clock::now() - start - nested).count();
        if (!result.attempts.empty())
            result.attempts.back().work = work;
    }
};

struct BundlePhase
{
    AttemptTimer* scope = AttemptTimer::active;
    Counter previous;
    explicit BundlePhase(Counter current)
    {
        if (scope)
            previous = std::exchange(scope->bundle, current);
    }
    ~BundlePhase() { if (scope) scope->bundle = previous; }
};

class WorkTimer
{
    AttemptTimer* scope = AttemptTimer::active;
    WorkTimer* parent = nullptr;
    StageWork* counter = nullptr;
    Clock::time_point start;
    Clock::duration children{};

public:
    explicit WorkTimer(Counter field, std::size_t count)
    {
        if (!scope)
            return;
        parent = std::exchange(scope->running, this);
        counter = &(scope->work.*(field ? field : scope->bundle));
        ++counter->calls;
        counter->items += count;
        start = Clock::now();
    }
    WorkTimer(const WorkTimer&) = delete;
    void iteration() { if (counter) ++counter->iterations; }
    ~WorkTimer()
    {
        if (!scope)
            return;
        const auto duration = Clock::now() - start;
        const double seconds = std::chrono::duration<double>(duration - children).count();
        counter->seconds += seconds;
        counter->longestSeconds = std::max(counter->longestSeconds, seconds);
        if (parent)
            parent->children += duration;
        scope->running = parent;
    }
};
} // namespace plasfm::detail
