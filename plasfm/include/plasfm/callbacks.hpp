#pragma once

#include <functional>
#include <cstddef>
#include <string_view>

namespace plasfm
{

enum class Stage
{
    Validation,
    TrackConstruction,
    Initialization,
    Registration,
    BundleAdjustment,
    ComponentMerge,
    Publication,
};

enum class DiagnosticSeverity
{
    Info,
    Warning,
    Error,
};

enum class WorkUnit { CandidatePairs, Resections, BundleIterations, RegisteredImages, PhotoPairs };

struct Progress
{
    Stage stage;
    WorkUnit unit;
    std::size_t completed;
    std::size_t total; ///< Budget for this pass. A search or BA may finish early.
};

struct Callbacks
{
    std::function<void(Stage, double)> onProgress;
    std::function<void(DiagnosticSeverity, std::string_view)> onDiagnostic;
    std::function<bool()> shouldCancel;
    std::function<void(const Progress&)> onWork;

    bool cancelled() const { return shouldCancel && shouldCancel(); }
    bool report(Stage stage, WorkUnit unit, std::size_t completed, std::size_t total) const
    {
        if (cancelled())
            return false;
        if (onWork)
            onWork({stage, unit, completed, total});
        return !cancelled();
    }
};

} // namespace plasfm
