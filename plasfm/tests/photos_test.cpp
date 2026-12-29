#include "plasfm/photos.hpp"
#include "../tools/photo_export.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <set>

namespace
{
using namespace plasfm;

std::vector<Photo> scene(const std::filesystem::path& dir, bool mask)
{
    std::vector<Photo> photos;
    for (int i = 0; i < 6; ++i)
    {
        const auto name = "camera_0" + std::to_string(i) + ".png";
        photos.push_back({dir / "images" / name, mask ? dir / "masks" / name : std::filesystem::path{}});
    }
    return photos;
}

void checkFrontEnd(const PhotoResult& out, bool masked)
{
    assert(out.input.images.size() == 6 && out.features.size() == 6);
    for (const auto& f : out.features)
        assert(f.seeds == 2000 && f.detail == 3840);
    assert(out.pairs.size() == 15);
    std::size_t before = 0, after = 0;
    for (const auto& p : out.pairs)
    {
        assert(p.first < p.second && p.seeds >= 10);
        before += p.candidates;
        after += p.retained;
    }
    assert(before == 11000 && after == 6220);
    assert(out.input.tracks.size() == (masked ? 597 : 1794));
    assert(out.removedByMask == (masked ? 1197 : 0));
    std::set<EntityId> observations;
    EntityId next = 1;
    for (const auto& track : out.input.tracks)
    {
        assert(track.id == next++ && track.observations.size() >= 2);
        EntityId previous = 0;
        for (const auto& obs : track.observations)
        {
            assert(obs.trackId == track.id && obs.imageId > previous && obs.imageId <= 6);
            assert(obs.id && observations.insert(obs.id).second && obs.scale > 0);
            previous = obs.imageId;
        }
    }
    assert(observations.size() == (masked ? 1343 : 4334));
    assert(out.removedStationary == 87);
    assert(validate(out.input));
}
} // namespace

int main(int argc, char** argv)
{
    assert(argc == 4);
    const bool masked = std::string(argv[2]) == "masked";
    const bool ordinary = std::string(argv[2]) == "hct";
    const bool perturbed = std::string(argv[2]) == "perturbed";
    const bool automatic = std::string(argv[2]) == "auto";
    const bool strict = std::string(argv[2]) == "strict";
    const bool window = std::string(argv[2]) == "window";
    const bool gpu = window || std::string(argv[2]) == "gpu";
    auto photos = scene(argv[1], masked);
    PhotoOptions options;
    options.requireGeometricFocal = strict;
    if (!automatic && !strict)
        options.focalLengthPixels = perturbed ? 960 : 700;
    options.solver.refineSharedIntrinsics = !masked;
    if (ordinary)
        options.matcher = PhotoMatcher::Hct;
    if (gpu)
        options.execution = PhotoExecution::PlaMatrixGpu;
    if (window)
        options.guidedCacheBytes = 2 * 1024 * 1024; // Two pairs per batch and a final partial batch.
    assert(runPhotos({}, options).reconstruction.status == Status::InvalidInput);
    PhotoOptions negative;
    negative.focalLengthPixels = -1;
    assert(runPhotos(photos, negative).reconstruction.status == Status::InvalidInput);
    auto invalid = photos;
    invalid[1] = invalid.front();
    assert(runPhotos(invalid, options).reconstruction.status == Status::InvalidInput);
    Callbacks stop;
    stop.shouldCancel = [] { return true; };
    assert(runPhotos(photos, options, stop).reconstruction.status == Status::Cancelled);
    if (std::string(argv[2]) == "graph")
    {
        using Edges = std::vector<std::array<EntityId, 2>>;
        for (auto bad : {Edges{}, Edges{{1, 1}}, Edges{{0, 1}}, Edges{{1, 7}}})
        {
            options.candidatePairs = std::move(bad);
            const auto rejected = runPhotos(photos, options);
            assert(rejected.reconstruction.status == Status::InvalidInput && rejected.features.empty());
        }
        Edges edges;
        for (EntityId i = 1; i <= photos.size(); ++i)
            for (EntityId j = i + 1; j <= photos.size() && j <= i + 2; ++j)
                edges.push_back({i, j});
        options.candidatePairs = edges;
        options.candidatePairs->push_back({2, 1});
        std::reverse(options.candidatePairs->begin(), options.candidatePairs->end());
        Callbacks monitor;
        std::size_t completed = 0;
        monitor.onWork = [&](const Progress& p) {
            if (p.unit == WorkUnit::PhotoPairs)
            {
                assert(p.stage == Stage::TrackConstruction && p.total == edges.size());
                assert(p.completed == completed++);
            }
        };
        const auto sparse = runPhotos(photos, options, monitor);
        assert(completed == edges.size() + 1 && sparse.pairs.size() == edges.size());
        for (std::size_t i = 0; i < sparse.pairs.size(); ++i)
            assert(sparse.pairs[i].first == edges[i][0] && sparse.pairs[i].second == edges[i][1]);
        assert(sparse.reconstruction.succeeded() && sparse.reconstruction.quality.registeredCameras == 6);
        return 0;
    }
    const auto out = runPhotos(photos, options);
    if (gpu)
    {
        assert(out.featureExecution.starts_with("plamatrix:cuda:"));
        assert(out.matchExecution.starts_with("plamatrix:cuda:"));
        assert(out.guidedExecution.starts_with("plamatrix:cuda:"));
        assert(out.features.size() == 6 && out.pairs.size() == 15);
        for (const auto& f : out.features) assert(f.seeds == 2000 && f.detail == 3840);
        assert(out.input.tracks.size() > 1500 && out.reconstruction.succeeded());
        assert(out.reconstruction.quality.registeredCameras == 6);
        assert(out.reconstruction.points.size() > 800);
        tools::exportPhotos(argv[3], out);
        return 0;
    }
    assert(out.featureExecution == "cpu" && out.matchExecution == "cpu");
    if (automatic || strict)
    {
        assert(out.calibration.source == FocalSource::DiagonalPrior);
        assert(out.calibration.testedPairs == 15 && !out.calibration.consensusPairs);
        assert(out.calibration.degeneratePairs + out.calibration.informativePairs == 15);
        assert(std::abs(out.calibration.initialFocalPixels - 50 * std::hypot(800, 600) /
                        std::hypot(36, 24)) < 1e-8);
        if (strict)
        {
            assert(out.reconstruction.status == Status::Failed);
            assert(out.reconstruction.diagnostics.back().code == "photos_focal_unobservable");
            assert(out.input.images.empty());
            assert(out.reconstruction.cameras.empty() && out.reconstruction.points.empty());
            return 0;
        }
    }
    else
    {
        assert(out.calibration.source == FocalSource::Provided);
        assert(out.calibration.initialFocalPixels == options.focalLengthPixels);
        assert(!out.calibration.testedPairs);
    }
    assert(out.reconstruction.calibrationGroups.size() == 1);
    const auto& report = out.reconstruction.calibrationGroups.front();
    assert(report.initialFocalPixels == out.calibration.initialFocalPixels);
    assert(report.source == out.calibration.source && report.finalFocalPixels > 0);
    assert(report.effectiveIntrinsicMask == out.reconstruction.effectiveIntrinsicMask);
    assert(report.imageIds.size() == 6);
    if (automatic)
    {
        assert(report.confidence == FocalConfidence::Low);
        assert(report.observability == FocalObservability::Weak);
        assert(std::find(report.reasons.begin(), report.reasons.end(), "diagonal_prior") != report.reasons.end());
    }
    if (ordinary)
    {
        assert(out.features.size() == 6 && out.pairs.size() == 15);
        assert(std::all_of(out.features.begin(), out.features.end(), [](const auto& f)
            { return f.seeds == 0 && f.detail == 3840; }));
        assert(out.input.tracks.size() == 1072 && out.reconstruction.succeeded());
        assert(out.reconstruction.cameras.size() == 6 && out.reconstruction.points.size() >= 450);
        return 0;
    }
    checkFrontEnd(out, masked);
    const auto& result = out.reconstruction;
    assert(result.succeeded() && result.cameras.size() == 6);
    assert(std::all_of(result.cameras.begin(), result.cameras.end(), [](const auto& c)
        { return c.registered && c.pose && c.model; }));
    if (perturbed)
    {
        // An uncertain initial focal used to discard a complete registered
        // block if releasing the full sensor failed the BA quality gate.
        assert(result.points.size() > 800);
        assert(std::none_of(result.diagnostics.begin(), result.diagnostics.end(),
            [](const auto& d) { return d.severity == DiagnosticSeverity::Error; }));
        return 0;
    }
    assert(std::none_of(result.diagnostics.begin(), result.diagnostics.end(),
        [](const auto& d) { return d.code == "track_calibration_retry"; }));
    if (automatic)
    {
        assert(std::any_of(result.diagnostics.begin(), result.diagnostics.end(),
            [](const auto& d) { return d.code == "photos_focal_prior" && d.severity == DiagnosticSeverity::Warning; }));
        assert(result.initialImageIds && (*result.initialImageIds)[0] == 3 && (*result.initialImageIds)[1] == 5);
        assert(result.assembledTrackIds.size() == 995 && result.points.size() == 847);
    }
    else
    {
        assert(result.initialImageIds && (*result.initialImageIds)[0] == 2 && (*result.initialImageIds)[1] == 4);
        assert(result.assembledTrackIds.size() == (masked ? 442 : 1051));
        assert(result.points.size() == (masked ? 417 : 877));
    }
    tools::exportPhotos(argv[3], out);
}
