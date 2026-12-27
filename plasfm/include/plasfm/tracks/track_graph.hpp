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
    bool cancelled = false;

    bool succeeded() const noexcept
    {
        return !cancelled && std::none_of(diagnostics.begin(), diagnostics.end(), [](const Diagnostic& diagnostic) {
            return diagnostic.severity == DiagnosticSeverity::Error;
        });
    }
};

TrackGraphResult buildTrackGraph(const std::vector<Observation>& observations,
                                 const std::vector<VerifiedPair>& verifiedPairs);

/** Cancellable variant. A cancelled graph contains no partial tracks. */
TrackGraphResult buildTrackGraph(const std::vector<Observation>& observations,
                                 const std::vector<VerifiedPair>& verifiedPairs,
                                 const Callbacks& callbacks);

} // namespace plasfm
