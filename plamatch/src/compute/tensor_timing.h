#pragma once

#include <array>
#include <chrono>
#include <cstddef>

namespace plamatch::tensor_detail
{
    // Optional per-thread wall clock for the standalone resident pipeline benchmark.
    // No device synchronization or clock reads when the observer is absent.
    enum class Stage
    {
        Pyramid, Seeds, Refine, Orient, Describe, Search, Local, Laplacian, LaplacianDetect, Selection, Export, InputCheck, Upload, Count
    };
    using StageTimes = std::array<double, static_cast<std::size_t>(Stage::Count)>;
    inline thread_local StageTimes* stageTimes = nullptr;

    inline thread_local bool synchronizeStages = false;

    class StageTimer
    {
        using Clock = std::chrono::steady_clock;
        StageTimes* _times = stageTimes;
        Stage _stage = Stage::Count;
        Clock::time_point _start{};

    public:
        explicit StageTimer(Stage stage) { next(stage); }
        ~StageTimer() { next(Stage::Count); }
        void next(Stage stage)
        {
            if (!_times) return;
            const auto now = Clock::now();
            if (_stage != Stage::Count)
                (*_times)[static_cast<std::size_t>(_stage)] += std::chrono::duration<double, std::milli>(now - _start).count();
            _start = now;
            _stage = stage;
        }
    };
}
