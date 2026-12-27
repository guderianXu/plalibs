#include "track_pair.hpp"
#include "five_point_essential.hpp"
#include "inverse_depth.hpp"
#include "../geometry/consensus.hpp"

#include "plasfm/bundle/frame_bundle.hpp"
#include "plasfm/geometry/camera_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <set>

namespace plasfm::initialization::detail
{
namespace
{
using Vector = placamera::Vector3;
using Matrix = plamatrix::Matrix3d;

struct Match
{
    Vector a, b;
    const TrackInput* track;
};

// Repeated feature locations are common in raw tracks. They must not
// supply a five-point basis by themselves or make a line look like a scene.
bool hasImageSpread(const std::vector<TrackInput>& tracks, std::size_t view)
{
    std::set<std::pair<double, double>> distinct;
    double meanX = 0, meanY = 0, xx = 0, xy = 0, yy = 0;
    for (const auto& track : tracks)
    {
        const auto& p = track.observations[view].pixel;
        if (!distinct.emplace(p.sample, p.line).second)
            continue;
        const double dx = p.sample - meanX, dy = p.line - meanY;
        meanX += dx / distinct.size();
        meanY += dy / distinct.size();
        xx += dx * (p.sample - meanX);
        xy += dx * (p.line - meanY);
        yy += dy * (p.line - meanY);
    }
    return distinct.size() >= 5 && xx * yy - xy * xy > 1.0e-12 * (xx + yy) * (xx + yy);
}

// Squared sine of the larger of the two angular epipolar errors. This
// form is invariant to the scale of E and of each calibrated ray.
double error(const Matrix& e, const Match& match)
{
    const auto& a = match.a;
    const auto& b = match.b;
    Vector ea{}, etb{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
        {
            ea[i] += e(i, j) * a[j];
            etb[j] += e(i, j) * b[i];
        }
    auto dot = [](const Vector& x, const Vector& y) {
        return x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
    };
    const double d = dot(b, ea);
    const double norm = std::min(dot(a, a) * dot(etb, etb), dot(b, b) * dot(ea, ea));
    return norm > 0 ? d * d / norm : std::numeric_limits<double>::infinity();
}

struct Consensus
{
    Matrix essential;
    double tolerance = 0;
};

std::optional<Consensus> robustModel(const std::vector<Match>& matches, double tolerance, std::uint64_t seed,
                                     const Callbacks& callbacks)
{
    if (matches.size() < 10)
        return std::nullopt;
    using geometry::detail::ConsensusLevels;
    const ConsensusLevels levels(tolerance);
    ConsensusLevels::Counts best{};
    std::array<Matrix, ConsensusLevels::count> models;
    geometry::detail::SampleSequence samples(seed);
    std::size_t iterations = 500;
    for (std::size_t iteration = 0; iteration < iterations; ++iteration)
    {
        if (callbacks.cancelled())
            return std::nullopt;
        const auto indices = samples.draw<5>(matches.size());
        std::array<Vector, 5> first{}, second{};
        for (std::size_t i = 0; i < indices.size(); ++i)
        {
            first[i] = matches[indices[i]].a;
            second[i] = matches[indices[i]].b;
        }
        for (const auto& essential : fivePointEssentialCandidates(first, second))
        {
            ConsensusLevels::Counts counts{};
            for (const auto& match : matches)
                levels.add(counts, error(essential, match));
            std::size_t budget = 0;
            for (std::size_t i = 0; i < counts.size(); ++i)
            {
                if (counts[i] <= best[i])
                    continue;
                models[i] = essential;
                best[i] = counts[i];
                const double ratio = static_cast<double>(counts[i]) / matches.size();
                const double bound = ratio >= 1.0 ? 10.0 : std::log(0.01) / std::log1p(-std::pow(ratio, 5));
                budget = std::max(budget, static_cast<std::size_t>(
                    std::clamp(bound, 10.0, static_cast<double>(iterations))));
            }
            if (budget)
                iterations = budget;
        }
    }
    const auto level = levels.select(best);
    if (best[level] < 10)
        return std::nullopt;
    return Consensus{models[level], levels.tolerance[level]};
}
} // namespace

std::optional<TrackPair> estimateTrackPair(const ImageInput& first, const ImageInput& second,
                                          const std::vector<TrackInput>& tracks, std::uint64_t seed,
                                          bool unknownFocal, const Callbacks& callbacks,
                                          RegistrationFailure& failure)
{
    const auto& a = dynamic_cast<const placamera::FramePinholeModel&>(*first.camera);
    const auto& b = dynamic_cast<const placamera::FramePinholeModel&>(*second.camera);
    failure.reason = "insufficient_image_spread";
    if (!hasImageSpread(tracks, 0) || !hasImageSpread(tracks, 1))
        return std::nullopt;
    std::vector<Match> matches;
    matches.reserve(tracks.size());
    for (const auto& track : tracks)
    {
        const auto left = a.imageToImagingLocus(track.observations[0].pixel);
        const auto right = b.imageToImagingLocus(track.observations[1].pixel);
        if (left && right)
            matches.push_back({left.value().direction, right.value().direction, &track});
    }
    const double gate = 0.002 * (static_cast<double>(a.imageSize().samples) + a.imageSize().lines);
    const auto model = robustModel(matches, gate / a.pinholeDefinition().intrinsics().focalX, seed, callbacks);
    failure.reason = "no_epipolar_consensus";
    if (!model)
        return std::nullopt;
    failure.geometricInliers = std::count_if(matches.begin(), matches.end(), [&](const auto& m) {
        return error(model->essential, m) < model->tolerance;
    });

    std::optional<placamera::Pose> best;
    std::vector<TrackInput> inliers;
    for (const auto& pose : relativePoses(model->essential, a.groundFrame()))
    {
        const auto trial = b.withPose(b.instanceId(), pose);
        std::vector<TrackInput> front;
        for (const auto& match : matches)
        {
            // A wider mask than the ranking threshold stabilizes the
            // cheirality decision against noisy measurements.
            if (!(error(model->essential, match) < model->tolerance))
                continue;
            const auto& obs = match.track->observations;
            const auto p = geometry::triangulatePair(a, obs[0].pixel, trial, obs[1].pixel);
            if (p.succeeded())
                front.push_back(*match.track);
        }
        if (front.size() > inliers.size())
        {
            best = pose;
            inliers = std::move(front);
        }
    }
    failure.stage = RegistrationStage::Triangulation;
    failure.positiveDepth = inliers.size();
    failure.reason = "insufficient_positive_depth";
    if (!best || inliers.size() < 8)
        return std::nullopt;
    failure.reason = "insufficient_image_spread";
    if (!hasImageSpread(inliers, 0) || !hasImageSpread(inliers, 1))
        return std::nullopt;

    std::size_t support = 0;
    if (unknownFocal)
    {
        // With an approximate focal, depth signs near infinity are not
        // reliable. Refine in inverse depth before deciding parallax support.
        std::vector<BearingPair> all, mask;
        for (const auto& m : matches)
        {
            all.push_back({m.a, m.b});
            if (error(model->essential, m) < model->tolerance)
                mask.push_back(all.back());
        }
        if (auto refined = refineRelativePose(*best, mask, a, b, callbacks))
            best = *refined;
        if (callbacks.cancelled())
            return std::nullopt;
        support = parallaxSupport(*best, all, a, b);
    }
    else
    {
        // Calibrated inputs retain scale-weighted adjustment of positive
        // points with a fixed baseline length.
        auto posed = second;
        posed.camera = std::make_shared<const placamera::FramePinholeModel>(b.withPose(b.instanceId(), *best));
        bundle::FrameBundleOptions settings;
        settings.refineScaleCameraPose = true;
        settings.callbacks = callbacks;
        auto refined = bundle::solveFrameBundle({first, posed}, inliers, settings);
        if (callbacks.cancelled())
            return std::nullopt;
        if (refined.succeeded())
            best = refined.cameras.at(1).pose();
        const auto trial = b.withPose(b.instanceId(), *best);
        for (const auto& track : inliers)
        {
            const auto& obs = track.observations;
            const auto p = geometry::triangulatePair(a, obs[0].pixel, trial, obs[1].pixel);
            if (p.succeeded() && p.value->triangulationAngleDegrees > 2.0 &&
                p.value->triangulationAngleDegrees < 178.0)
                ++support;
        }
    }
    failure.reason = "insufficient_parallax";
    if (!support)
        return std::nullopt;
    return TrackPair{*best, support};
}
} // namespace plasfm::initialization::detail
