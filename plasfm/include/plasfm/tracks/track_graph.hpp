#pragma once

#include "plasfm/problem.hpp"
#include "plasfm/result.hpp"

#include <algorithm>
#include <vector>

namespace plasfm
{

struct TrackGraphResult
{
    std::vector<TrackInput> tracks;
    std::vector<Diagnostic> diagnostics;

    bool succeeded() const noexcept
    {
        return std::none_of(diagnostics.begin(), diagnostics.end(), [](const Diagnostic& diagnostic) {
            return diagnostic.severity == DiagnosticSeverity::Error;
        });
    }
};

TrackGraphResult buildTrackGraph(const std::vector<Observation>& observations,
                                 const std::vector<VerifiedPair>& verifiedPairs);

} // namespace plasfm
