#pragma once

#include <functional>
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

struct Callbacks
{
    std::function<void(Stage, double)> onProgress;
    std::function<void(DiagnosticSeverity, std::string_view)> onDiagnostic;
    std::function<bool()> shouldCancel;
};

} // namespace plasfm
