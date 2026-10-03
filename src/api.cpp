#include "plasfm/sfm.hpp"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace plasfm
{

namespace
{

void addDiagnostic(std::vector<Diagnostic>* diagnostics,
                   DiagnosticSeverity severity,
                   const char* code,
                   const char* message)
{
    if (diagnostics != nullptr)
    {
        diagnostics->push_back(Diagnostic{severity, code, message});
    }
}

} // namespace

bool validate(const Problem& problem, std::vector<Diagnostic>* diagnostics)
{
    bool valid = true;
    if (problem.images.empty())
    {
        addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                      "empty_images", "at least one image is required");
        valid = false;
    }

    std::unordered_set<EntityId> imageIds;
    for (const ImageInput& image : problem.images)
    {
        if (image.id == 0 || !imageIds.insert(image.id).second)
        {
            addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                          "invalid_image_id", "image IDs must be non-zero and unique");
            valid = false;
        }
        if (!image.camera)
        {
            addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                          "missing_camera", "every image must provide a PlaCamera model");
            valid = false;
        }
    }

    if (problem.verifiedPairs.empty() && problem.tracks.empty())
    {
        addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                      "missing_observations", "verified pairs or tracks are required");
        valid = false;
    }

    std::unordered_map<EntityId, const Observation*> observationsById;
    observationsById.reserve(problem.observations.size());
    for (const Observation& observation : problem.observations)
    {
        if (observation.id == 0 || !observationsById.emplace(observation.id, &observation).second ||
            observation.imageId == 0 || !imageIds.contains(observation.imageId) ||
            observation.scale <= 0.0)
        {
            addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                          "invalid_observation", "raw observations must have unique IDs, known images and positive scales");
            valid = false;
        }
    }

    if (!problem.verifiedPairs.empty() && problem.observations.empty())
    {
        addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                      "missing_raw_observations", "verified pairs require the referenced raw observations");
        valid = false;
    }

    if (!problem.verifiedPairs.empty() && !problem.tracks.empty())
    {
        addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                      "ambiguous_observations", "provide verified pairs or pre-built tracks, not both");
        valid = false;
    }

    std::unordered_set<EntityId> verifiedPairIds;
    std::unordered_set<EntityId> verifiedMatchIds;
    for (const VerifiedPair& pair : problem.verifiedPairs)
    {
        if (pair.id == 0 || !verifiedPairIds.insert(pair.id).second ||
            pair.firstImageId == 0 || pair.secondImageId == 0 ||
            pair.firstImageId == pair.secondImageId ||
            !imageIds.contains(pair.firstImageId) || !imageIds.contains(pair.secondImageId))
        {
            addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                          "invalid_verified_pair", "verified pairs must have unique IDs and reference two distinct known images");
            valid = false;
        }
        if (pair.inliers.empty())
        {
            addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                          "empty_verified_pair", "verified pairs must contain at least one inlier");
            valid = false;
        }
        for (const VerifiedMatch& match : pair.inliers)
        {
            if (match.id == 0 || !verifiedMatchIds.insert(match.id).second)
            {
                addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                              "invalid_verified_match", "verified matches must have unique non-zero IDs");
                valid = false;
            }
            const auto first = observationsById.find(match.firstObservationId);
            const auto second = observationsById.find(match.secondObservationId);
            if (first == observationsById.end() || second == observationsById.end() ||
                first->second->imageId != pair.firstImageId ||
                second->second->imageId != pair.secondImageId)
            {
                addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                              "invalid_verified_match", "verified matches must reference observations from their ordered image pair");
                valid = false;
            }
        }
    }

    std::unordered_set<EntityId> trackIds;
    std::unordered_set<EntityId> observationIds;
    for (const TrackInput& track : problem.tracks)
    {
        if (track.id == 0 || !trackIds.insert(track.id).second || track.observations.empty())
        {
            addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                          "invalid_track", "tracks must have unique non-zero IDs and observations");
            valid = false;
        }
        for (const Observation& observation : track.observations)
        {
            if (observation.id == 0 || !observationIds.insert(observation.id).second ||
                observation.imageId == 0 || !imageIds.contains(observation.imageId) ||
                observation.trackId != track.id || observation.scale <= 0.0)
            {
                addDiagnostic(diagnostics, DiagnosticSeverity::Error,
                              "invalid_observation", "observations must have unique IDs, known images, owning tracks and positive scales");
                valid = false;
            }
        }
    }

    return valid;
}

Result run(const Problem& problem, const Options&, const Callbacks& callbacks)
{
    Result result;
    callbacks.onProgress ? callbacks.onProgress(Stage::Validation, 0.0) : void();
    if (!validate(problem, &result.diagnostics))
    {
        result.status = Status::InvalidInput;
        for (const Diagnostic& diagnostic : result.diagnostics)
        {
            if (callbacks.onDiagnostic)
            {
                callbacks.onDiagnostic(diagnostic.severity, diagnostic.message);
            }
        }
        return result;
    }

    if (callbacks.shouldCancel && callbacks.shouldCancel())
    {
        result.status = Status::Cancelled;
        return result;
    }

    result.status = Status::NotImplemented;
    result.diagnostics.push_back({DiagnosticSeverity::Info,
                                  "pipeline_not_started",
                                  "SfM pipeline stages will be added after the public contract slice"});
    return result;
}

} // namespace plasfm
