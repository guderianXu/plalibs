#pragma once

#include "plasfm/callbacks.hpp"

#include <string>
#include <vector>

namespace plasfm
{

enum class Status
{
    Success,
    InvalidInput,
    UnsupportedCameraModel,
    Cancelled,
    Failed,
    NotImplemented,
};

struct Diagnostic
{
    DiagnosticSeverity severity = DiagnosticSeverity::Info;
    std::string code;
    std::string message;
};

struct Result
{
    Status status = Status::Failed;
    std::vector<Diagnostic> diagnostics;

    bool succeeded() const noexcept
    {
        return status == Status::Success;
    }
};

} // namespace plasfm
