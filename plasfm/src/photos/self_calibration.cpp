#include "self_calibration.hpp"

#include <plamatch/geometry.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <optional>
#include <set>

namespace plasfm::photos
{
namespace
{
using Matrix = std::array<double, 9>;
using Pixel = placamera::ImageCoordinate;
using Pair = std::pair<EntityId, EntityId>;
using Sample = std::pair<Pixel, Pixel>;

// Normalize image coordinates about the center, in units of one diagonal.
// For T mapping normalized points into pixels the new F is T^T F T.
Matrix centered(Matrix f, double width, double height, double diagonal)
{
    for (int row = 0; row < 9; row += 3)
    {
        f[row + 2] += f[row] * width / 2 + f[row + 1] * height / 2;
        f[row] *= diagonal;
        f[row + 1] *= diagonal;
    }
    for (int col = 0; col < 3; ++col)
    {
        f[col + 6] += f[col] * width / 2 + f[col + 3] * height / 2;
        f[col] *= diagonal;
        f[col + 3] *= diagonal;
    }
    return f;
}

// For rank-two F, E = K^T F K is essential iff its two nonzero singular
// values coincide. Evaluate ((s1^2 - s2^2)/(s1^2 + s2^2))^2 without an SVD.
double mismatch(Matrix e, double logFocal)
{
    const double focal = std::exp(logFocal);
    for (int row = 0; row < 3; ++row)
    {
        // K = diag(f,f,1). Scale the first two columns and first two rows.
        for (int col = 0; col < 2; ++col)
        {
            e[3 * row + col] *= focal;
            e[3 * col + row] *= focal;
        }
    }
    double trace = 0, squared = 0;
    for (int row = 0; row < 9; row += 3)
        for (int col = 0; col < 9; col += 3)
        {
            const double v = e[row] * e[col] + e[row + 1] * e[col + 1] + e[row + 2] * e[col + 2];
            if (row == col)
                trace += v;
            squared += v * v;
        }
    return trace > 0 ? std::max(0., 2 * squared / (trace * trace) - 1) : 1;
}

std::optional<double> focalMinimum(const Matrix& f)
{
    // Search in log space to cover wide and telephoto lenses uniformly.
    // An endpoint, flat profile or large remaining mismatch is not a focal estimate.
    const double lower = std::log(0.18), step = (std::log(4.0) - lower) / 64;
    int best = 0;
    double cost = 1;
    for (int i = 0; i <= 64; ++i)
    {
        const double value = mismatch(f, lower + i * step);
        if (value < cost)
        {
            best = i;
            cost = value;
        }
    }
    if (best == 0 || best == 64)
        return std::nullopt;
    double a = lower + (best - 1) * step, b = a + 2 * step;
    for (int iter = 0; iter < 38; ++iter)
    {
        const double left = a + (b - a) / 3, right = b - (b - a) / 3;
        if (mismatch(f, left) < mismatch(f, right))
            b = right;
        else
            a = left;
    }
    const double x = (a + b) / 2, minimum = mismatch(f, x);
    const double flank = std::min(mismatch(f, x - std::log(1.25)), mismatch(f, x + std::log(1.25)));
    if (minimum > 0.0025 || flank - minimum < 1e-4)
        return std::nullopt;
    return x;
}

struct Correspondences
{
    std::vector<plamatch::Keypoint> first, second;
    std::vector<plamatch::Match> matches;

    explicit Correspondences(const std::vector<Sample>& observations)
    {
        // Multiple orientation rows at identical coordinates cannot vote twice.
        std::set<std::array<double, 4>> seen;
        for (const auto& [a, b] : observations)
        {
            if (!seen.insert({a.sample, a.line, b.sample, b.line}).second)
                continue;
            const auto index = matches.size();
            first.push_back({.x = a.sample, .y = a.line, .detectorId = index, .sourceId = index});
            second.push_back({.x = b.sample, .y = b.line, .detectorId = index, .sourceId = index});
            matches.push_back({index, index});
        }
    }
};

std::optional<double> estimatePair(const std::vector<Sample>& samples, double width, double height,
                                   double diagonal)
{
    const Correspondences data(samples);
    const std::size_t n = data.matches.size();
    if (n < 24)
        return std::nullopt;
    plamatch::GeometryOptions options;
    options.model = plamatch::GeometryModel::Fundamental;
    options.threshold = std::clamp(0.0009 * diagonal, 0.75, 2.5);
    options.minInliers = std::max<std::size_t>(24, (n + 2) / 3);
    options.maxIterations = 1024;
    const auto fundamental = plamatch::verifyGeometry(data.first, data.second, data.matches, options);
    if (!fundamental.success)
        return std::nullopt;
    const auto x = focalMinimum(centered(fundamental.matrix, width, height, diagonal));
    if (!x)
        return std::nullopt;

    // A plane or pure rotation can fit an entire family of epipolar models.
    // Test transfer on exactly the points used for the focal constraint.
    options.model = plamatch::GeometryModel::Homography;
    options.threshold *= 2.5;
    options.minInliers = (9 * fundamental.inliers.size() + 9) / 10;
    options.maxIterations = 128;
    if (plamatch::verifyGeometry(data.first, data.second, fundamental.inliers, options).success)
        return std::nullopt;
    return x;
}
} // namespace

PhotoCalibration estimateFocal(std::span<const TrackInput> tracks, std::size_t width,
                               std::size_t height, const Callbacks& callbacks)
{
    const double diagonal = std::hypot(double(width), double(height));
    // A nominal 50 mm lens on a 36 x 24 mm frame gives a reproducible angular
    // starting scale when translation makes every focal equally admissible.
    // It is not held fixed and is never reported as a geometric measurement.
    const double prior = 50.0 / std::hypot(36.0 / diagonal, 24.0 / diagonal);
    PhotoCalibration result{FocalSource::DiagonalPrior, prior};
    const auto visit = [&](auto&& append)
    {
        for (const auto& track : tracks)
        {
            const auto& obs = track.observations;
            for (std::size_t i = 0; i < obs.size(); ++i)
                for (std::size_t j = i + 1; j < obs.size(); ++j)
                    append(Pair{obs[i].imageId, obs[j].imageId}, obs[i].pixel, obs[j].pixel);
        }
    };
    std::map<Pair, std::size_t> counts;
    visit([&](Pair key, Pixel, Pixel) { ++counts[key]; });
    std::vector<std::pair<std::size_t, Pair>> order;
    for (const auto& [key, n] : counts)
        if (n >= 24)
            order.emplace_back(n, key);
    std::sort(order.rbegin(), order.rend());
    // Bound both the number of robust fits and the storage of per-pair samples.
    std::map<Pair, std::vector<Sample>> pairs;
    for (std::size_t i = 0; i < std::min<std::size_t>(32, order.size()); ++i)
        pairs[order[i].second].reserve(order[i].first);
    visit([&](Pair key, Pixel a, Pixel b) {
        const auto it = pairs.find(key);
        if (it != pairs.end())
            it->second.emplace_back(a, b);
    });

    std::vector<double> estimates;
    for (const auto& [ids, samples] : pairs)
    {
        if (callbacks.shouldCancel && callbacks.shouldCancel())
            return {};
        ++result.testedPairs;
        if (auto value = estimatePair(samples, double(width), double(height), diagonal))
            estimates.push_back(*value);
        else
            ++result.degeneratePairs;
    }
    result.informativePairs = estimates.size();
    // Require a majority of the informative pairs to agree. With several
    // views a single apparently sharp minimum is insufficient evidence.
    const std::size_t required = pairs.size() > 1 ? 2 : 1;
    if (estimates.size() < required)
        return result;
    std::sort(estimates.begin(), estimates.end());
    const auto median = [](const auto& v) { return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2; };
    const double middle = median(estimates);
    std::erase_if(estimates, [&](double f) { return std::abs(f - middle) > std::log(1.2); });
    if (estimates.size() >= required && 2 * estimates.size() > result.informativePairs)
    {
        result.source = FocalSource::Geometry;
        result.initialFocalPixels = diagonal * std::exp(median(estimates));
        result.consensusPairs = estimates.size();
    }
    return result;
}
} // namespace plasfm::photos
