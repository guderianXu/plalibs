#include "photo_tracks.hpp"
#include "../calibration.hpp"
#include "self_calibration.hpp"

#include <placamera/frame_camera.h>
#include <plamatch/guided_hct.h>

#include <algorithm>
#include <cmath>
#include <list>
#include <memory>
#include <set>
#include <stdexcept>

namespace plasfm
{
namespace
{
using namespace plamatch;

// Use a single, quantized luminance plane for all HCT octaves. Even a one
// code-value difference near a plateau can change the selected extrema.
GrayImage luminance(const Image& image)
{
    GrayImage gray{image.width, image.height, std::vector<float>(image.width * image.height)};
    for (std::size_t i = 0; i < gray.gray.size(); ++i)
    {
        const auto* rgb = image.rgb.data() + 3 * i;
        const int code = static_cast<int>(0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]);
        gray.gray[i] = static_cast<float>(code / 255.0);
    }
    return gray;
}

ImageInput unposed(EntityId id, std::size_t width, std::size_t height, double focal)
{
    const placamera::FrameId frame{"local"};
    const auto origin = placamera::Pose::create(frame, {0, 0, 0}, {1, 0, 0, 0, 1, 0, 0, 0, 1});
    const auto definition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"shared"},
        placamera::FrameIntrinsics{focal, focal, 0.5 * width, 0.5 * height},
        placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter, frame);
    const auto name = std::to_string(id);
    const placamera::ImageId source{name};
    using Frame = placamera::FramePinholeModel;
    return {id, source, std::make_shared<const Frame>(Frame::create(
        placamera::CameraInstanceId{name}, source, definition,
        placamera::ImageSize{static_cast<int>(width), static_cast<int>(height)}, origin))};
}

bool makeTracks(std::span<const Photo> images, const PhotoOptions& options, const Callbacks& callbacks,
                PhotoResult& output)
{
    if (images.size() < 2 || !std::isfinite(options.focalLengthPixels) || options.focalLengthPixels < 0 ||
        !options.keypointsPerMegapixel || !options.solver.refineCameraPose || options.solver.bundleMaxIterations < 1)
        throw std::invalid_argument("expected at least two frames, a nonnegative focal length and valid solver settings");
    std::set<std::array<EntityId, 2>> edges;
    if (options.candidatePairs)
    {
        for (auto [a, b] : *options.candidatePairs)
        {
            if (a == b || a == 0 || b == 0 || a > images.size() || b > images.size())
                throw std::invalid_argument("candidate pair must reference two distinct one-based image IDs");
            edges.insert({std::min(a, b), std::max(a, b)});
        }
        if (edges.empty())
            throw std::invalid_argument("empty photo matching graph");
    }
    std::set<std::filesystem::path> paths;
    for (const auto& p : images)
        if (p.path.empty() || !paths.insert(std::filesystem::weakly_canonical(p.path)).second)
            throw std::invalid_argument("supply distinct, nonempty image paths");

    const auto continueAt = [&](double fraction)
    {
        if (callbacks.onProgress)
            callbacks.onProgress(Stage::TrackConstruction, fraction);
        return !callbacks.shouldCancel || !callbacks.shouldCancel();
    };

    const bool guided = options.matcher == PhotoMatcher::GuidedHct;
    if (!guided && options.matcher != PhotoMatcher::Hct)
        throw std::invalid_argument("unknown photo matcher");
    MatchOptions matching;
    switch (options.execution)
    {
    case PhotoExecution::Cpu: break;
    case PhotoExecution::PlaMatrixAuto: matching.execution.execution = Execution::PlaMatrixAuto; break;
    case PhotoExecution::PlaMatrixGpu: matching.execution.execution = Execution::PlaMatrixGpu; break;
    default: throw std::invalid_argument("unknown photo execution device");
    }
    GuidedHctBuilder builder;
    const bool batchGuided = guided && options.execution != PhotoExecution::Cpu;
    bool keepScene = false;
    std::size_t capacity = 0, chunkLimit = 1;
    std::vector<GuidedHctIndex> levels;
    std::vector<HctIndex> direct;
    photos::FeatureViews features;
    // Feature views remain valid until the graph has been compacted.
    if (guided)
        levels.reserve(images.size());
    else
        direct.reserve(images.size());
    for (std::size_t i = 0; i < images.size(); ++i)
    {
        if (!continueAt(0.4 * i / images.size()))
            return false;
        const auto gray = luminance(loadImage(images[i].path));
        if (i && (gray.width != features.front().get().width || gray.height != features.front().get().height))
            throw std::invalid_argument("a shared frame calibration requires images of equal size");
        const double quota = double(gray.width * gray.height) / 1'000'000.0 * options.keypointsPerMegapixel;
        if (quota > 10'000'000)
            throw std::invalid_argument("requested more than ten million detail features per image");
        const auto limit = std::max<std::size_t>(1, static_cast<std::size_t>(quota));
        if (guided)
        {
            GuidedHctOptions extraction;
            extraction.execution = matching.execution.execution;
            extraction.detailLimit = limit;
            extraction.seedLimit = std::max<std::size_t>(2000, limit / 10);
            extraction.downscale = options.downscale;
            if (batchGuided)
            {
                // Per seed: 64 descriptor bytes, XY, two IDs and one row index.
                // Each detail row has a descriptor and Int32 source code. Allow
                // another byte per row for the two target offset tables.
                const auto imageBytes = 69 * extraction.detailLimit + 96 * extraction.seedLimit;
                capacity = options.guidedCacheBytes / imageBytes;
                keepScene = capacity >= images.size();
                chunkLimit = keepScene ? 16 : std::clamp<std::size_t>(capacity / 2, 1, 16);
                extraction.preloadDeviceDetail = keepScene;
            }
            auto& f = levels.emplace_back(builder.extract(gray, extraction));
            features.emplace_back(f.detail);
            output.features.push_back({f.seeds.features().keypoints.size(), f.detail.keypoints.size()});
        }
        else
        {
            HctOptions extraction;
            extraction.execution = matching.execution;
            extraction.maxKeypoints = limit;
            extraction.downscale = options.downscale;
            auto& index = direct.emplace_back(extractHct(gray, extraction));
            features.emplace_back(index.features());
            output.features.push_back({0, index.features().keypoints.size()});
        }
        if (i == 0) output.featureExecution = features.back().get().execution;
    }

    photos::TrackBuilder tracks(features);
    const auto pairCount = options.candidatePairs ? edges.size() : images.size() * (images.size() - 1) / 2;
    std::vector<std::array<std::size_t, 2>> pending;
    pending.reserve(chunkLimit);
    // Keep recently used endpoints between chunks without changing edge order.
    // Each chunk has at most capacity distinct endpoints, except the one-pair minimum.
    std::list<std::size_t> recent;
    std::vector<std::list<std::size_t>::iterator> slots;
    if (batchGuided && !keepScene && capacity >= 2) slots.assign(images.size(), recent.end());
    const auto touch = [&](std::size_t index) {
        auto& it = slots[index];
        if (it != recent.end())
            recent.splice(recent.begin(), recent, it);
        else
        {
            if (recent.size() == capacity)
            {
                const auto old = recent.back();
                levels[old].clearDeviceCache();
                slots[old] = recent.end();
                recent.pop_back();
            }
            recent.push_front(index);
            it = recent.begin();
        }
    };
    const auto reportPair = [&] {
        return callbacks.report(Stage::TrackConstruction, WorkUnit::PhotoPairs, output.pairs.size(), pairCount) &&
               continueAt(0.4 + 0.55 * output.pairs.size() / pairCount);
    };
    const auto flush = [&] {
        if (pending.empty()) return true;
        if (!reportPair()) return false;
        if (!slots.empty())
            for (const auto& edge : pending)
                for (auto index : edge) touch(index);
        std::vector<GuidedHctResult> batch;
        if (batchGuided) batch = matchGuidedHctBatch(levels, pending, matching);
        for (std::size_t i = 0; i < pending.size(); ++i)
        {
            if (i && !reportPair()) return false;
            const auto [a, b] = pending[i];
            std::size_t seeds = 0;
            MatchResult pair;
            if (guided)
            {
                auto result = batchGuided ? std::move(batch[i]) : matchGuidedHct(levels[a], levels[b], matching);
                if (output.pairs.empty()) output.matchExecution = result.seeds.execution;
                if (output.guidedExecution.empty() && result.seeds.matches.size() >= 10 &&
                    !levels[a].detail.keypoints.empty() && !levels[b].detail.keypoints.empty())
                    output.guidedExecution = result.expanded.execution;
                seeds = result.seeds.matches.size();
                pair = std::move(result.expanded);
            }
            else
            {
                pair = matchHct(direct[a], direct[b], matching);
                if (output.pairs.empty()) output.matchExecution = pair.execution;
            }
            const auto& matches = pair.matches;
            const bool accepted = matches.size() >= 10;
            output.pairs.push_back({a + 1, b + 1, seeds, pair.beforeLocalFilter, accepted ? matches.size() : 0});
            if (accepted) tracks.connect(a, b, matches);
        }
        if (batchGuided && capacity < 2)
            for (const auto& [a, b] : pending)
            {
                levels[a].clearDeviceCache();
                levels[b].clearDeviceCache();
            }
        pending.clear();
        return true;
    };
    const auto match = [&](std::size_t a, std::size_t b) {
        pending.push_back({a, b});
        return pending.size() < chunkLimit || flush();
    };
    if (options.candidatePairs)
    {
        for (const auto& [a, b] : edges)
            if (!match(a - 1, b - 1))
                return false;
    }
    else
    {
        for (std::size_t a = 0; a < images.size(); ++a)
            for (std::size_t b = a + 1; b < images.size(); ++b)
                if (!match(a, b))
                    return false;
    }
    if (!flush()) return false;
    if (batchGuided)
        for (const auto& image : levels) image.clearDeviceCache();
    if (!callbacks.report(Stage::TrackConstruction, WorkUnit::PhotoPairs, pairCount, pairCount) || !continueAt(0.95))
        return false;
    tracks.finish(images, options, output);
    const auto& size = features.front().get();
    if (options.focalLengthPixels > 0)
        output.calibration = {FocalSource::Provided, options.focalLengthPixels};
    else if (!output.input.tracks.empty())
    {
        output.calibration = photos::estimateFocal(output.input.tracks, size.width, size.height, callbacks);
        if (output.calibration.source == FocalSource::Unavailable)
            return false;
    }
    if (output.calibration.initialFocalPixels > 0 &&
        !(options.requireGeometricFocal && output.calibration.source == FocalSource::DiagonalPrior))
        for (std::size_t i = 0; i < images.size(); ++i)
            output.input.images.push_back(unposed(i + 1, size.width, size.height, output.calibration.initialFocalPixels));
    return continueAt(1.0);
}
} // namespace

PhotoResult runPhotos(std::span<const Photo> images, const PhotoOptions& options, const Callbacks& callbacks)
{
    PhotoResult output;
    auto& result = output.reconstruction;
    const auto failure = [&](Status status, const char* code, const std::string& message)
    {
        result.status = status;
        result.diagnostics.push_back({DiagnosticSeverity::Error, code, message});
        if (callbacks.onDiagnostic)
            callbacks.onDiagnostic(DiagnosticSeverity::Error, message);
    };
    try
    {
        if (!makeTracks(images, options, callbacks, output))
            failure(Status::Cancelled, "photos_cancelled", "cancelled during photo processing");
        else if (output.input.tracks.empty())
            failure(Status::Failed, "photos_no_tracks", "no multi-view tracks survived image matching");
        else if (options.requireGeometricFocal && output.calibration.source == FocalSource::DiagonalPrior)
            failure(Status::Failed, "photos_focal_unobservable", "insufficient geometric evidence for focal length");
        else
        {
            auto solver = options.solver;
            solver.initializeFromTracks = true;
            if (options.focalLengthPixels == 0)
                solver.refineFocalDuringRegistration = true;
            result = run(output.input, solver, callbacks);
            detail::includePhotoEvidence(result, output.calibration.source, output.calibration.consensusPairs);
            if (output.calibration.source == FocalSource::DiagonalPrior)
            {
                Diagnostic warning{DiagnosticSeverity::Warning, "photos_focal_prior",
                    "weak focal constraints, initialized from the image diagonal (50 mm equivalent). "
                    "Focal length, distortion and depth may be ambiguous."};
                if (callbacks.onDiagnostic)
                    callbacks.onDiagnostic(warning.severity, warning.message);
                result.diagnostics.insert(result.diagnostics.begin(), std::move(warning));
            }
        }
    }
    catch (const std::invalid_argument& e)
    {
        failure(Status::InvalidInput, "invalid_photos", e.what());
    }
    catch (const std::runtime_error& e)
    {
        failure(Status::Failed, "photo_reconstruction_failed", e.what());
    }
    return output;
}
} // namespace plasfm
