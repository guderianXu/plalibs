#include "photo_tracks.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>

namespace plasfm::photos
{
namespace
{
constexpr auto missing = std::numeric_limits<std::size_t>::max();
using Tracks = std::vector<TrackInput>;

bool stationary(const TrackInput& track)
{
    const auto& obs = track.observations;
    const int required = obs.size() == 2 ? 1 : (obs.size() <= 4 ? 2 : 3);
    for (const auto& a : obs)
    {
        int neighbors = 0;
        for (const auto& b : obs)
        {
            if (&a == &b || std::max(a.scale, b.scale) > 2 * std::min(a.scale, b.scale))
                continue;
            const double radius = 2 * (a.scale + b.scale);
            const double dx = a.pixel.sample - b.pixel.sample, dy = a.pixel.line - b.pixel.line;
            if (dx * dx + dy * dy <= radius * radius && ++neighbors >= required)
                return true;
        }
    }
    return false;
}

struct Projection
{
    float x, y;
    std::size_t track;
};

using Views = std::vector<std::vector<Projection>>;
Views projections(const Tracks& tracks, std::size_t images)
{
    Views result(images);
    for (std::size_t t = 0; t < tracks.size(); ++t)
        for (const auto& obs : tracks[t].observations)
            result[obs.imageId - 1].push_back(
                {static_cast<float>(obs.pixel.sample), static_cast<float>(obs.pixel.line), t});
    return result;
}

void retain(Tracks& tracks, const std::vector<unsigned char>& flags, bool value)
{
    std::size_t out = 0;
    for (std::size_t i = 0; i < tracks.size(); ++i)
        if ((flags[i] != 0) == value)
        {
            if (out != i)
                tracks[out] = std::move(tracks[i]);
            ++out;
        }
    tracks.resize(out);
}

// Fill the sparsest image first, then count tracks already chosen by
// previous images against each cell. A quota never splits a track.
void limitTracks(Tracks& tracks, std::size_t images, std::size_t width, std::size_t height, std::size_t limit)
{
    if (!limit || tracks.size() <= limit)
        return;
    auto views = projections(tracks, images);
    std::stable_sort(views.begin(), views.end(), [](const auto& a, const auto& b) { return a.size() < b.size(); });
    std::vector<float> weights(tracks.size());
    for (std::size_t t = 0; t < tracks.size(); ++t)
        for (const auto& obs : tracks[t].observations)
            weights[t] += 1.0F / static_cast<float>(obs.scale);

    std::size_t side = 16;
    while (side * side > limit)
        side /= 2;
    std::vector<unsigned char> chosen(tracks.size());
    for (const auto& view : views)
    {
        if (view.size() <= limit)
        {
            for (const auto& p : view)
                chosen[p.track] = 1;
            continue;
        }
        std::vector<std::vector<std::size_t>> bins(side * side);
        std::vector<std::size_t> counts(bins.size());
        std::size_t total = 0;
        for (const auto& p : view)
        {
            const auto x = std::min(side - 1, static_cast<std::size_t>(p.x * side / width));
            const auto y = std::min(side - 1, static_cast<std::size_t>(p.y * side / height));
            const auto bin = y * side + x;
            if (chosen[p.track])
            {
                ++counts[bin];
                ++total;
            }
            else
                bins[bin].push_back(p.track);
        }
        using Entry = std::pair<std::size_t, std::size_t>;
        std::priority_queue<Entry, std::vector<Entry>, std::greater<>> queue;
        for (std::size_t i = 0; i < bins.size(); ++i)
        {
            auto& bin = bins[i];
            if (bin.empty())
                continue;
            std::sort(bin.begin(), bin.end(), [&](auto a, auto b) {
                return std::tie(weights[a], a) < std::tie(weights[b], b);
            });
            queue.emplace(counts[i], i);
        }
        while (total < limit && !queue.empty())
        {
            const auto [count, i] = queue.top();
            queue.pop();
            chosen[bins[i].back()] = 1;
            bins[i].pop_back();
            if (!bins[i].empty())
                queue.emplace(count + 1, i);
            ++total;
        }
    }
    retain(tracks, chosen, true);
}

float distanceSquared(const Projection& a, const Projection& b)
{
    const float x = a.x - b.x, y = a.y - b.y;
    return x * x + y * y;
}

// Scan neighbours by x distance. Stop as soon as even the lower bound
// exceeds the fifth distance, counting the query itself.
float clusterRadius(std::vector<Projection> seeds)
{
    std::sort(seeds.begin(), seeds.end(), [](const auto& a, const auto& b) { return a.x < b.x; });
    std::vector<float> distances;
    distances.reserve(seeds.size());
    for (std::size_t i = 0; i < seeds.size(); ++i)
    {
        std::array<float, 5> nearest;
        nearest.fill(std::numeric_limits<float>::infinity());
        std::size_t left = i, right = i;
        while (left || right < seeds.size())
        {
            const bool before = left && (right == seeds.size() ||
                seeds[i].x - seeds[left - 1].x < seeds[right].x - seeds[i].x);
            const auto& p = seeds[before ? --left : right++];
            const float dx = p.x - seeds[i].x;
            if (dx * dx >= nearest.back())
                break;
            const float d = distanceSquared(p, seeds[i]);
            if (d < nearest.back())
            {
                nearest.back() = d;
                for (auto j = nearest.size() - 1; j && nearest[j] < nearest[j - 1]; --j)
                    std::swap(nearest[j], nearest[j - 1]);
            }
        }
        distances.push_back(nearest.back());
    }
    const auto mid = distances.begin() + distances.size() / 2;
    std::nth_element(distances.begin(), mid, distances.end());
    return 2.0F * std::sqrt(*mid);
}

void expandSuppression(const Views& views, std::vector<unsigned char>& removed)
{
    std::vector<unsigned char> processed(views.size());
    for (;;)
    {
        std::size_t best = missing, most = 10;
        for (std::size_t i = 0; i < views.size(); ++i)
        {
            if (processed[i])
                continue;
            const auto count = static_cast<std::size_t>(std::count_if(views[i].begin(), views[i].end(),
                [&](const auto& p) { return removed[p.track]; }));
            if (count > most)
            {
                best = i;
                most = count;
            }
        }
        if (best == missing)
            return;
        processed[best] = 1;
        const auto& view = views[best];
        std::vector<Projection> seeds;
        for (const auto& p : view)
            if (removed[p.track])
                seeds.push_back(p);
        const auto radius = clusterRadius(std::move(seeds));
        if (!(radius > 0))
            continue;
        auto sorted = view;
        std::sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) { return a.x < b.x; });
        // Visit in track order. Each decision is immediately visible to the
        // next projection, including when it belongs to a different image.
        for (const auto& p : view)
        {
            if (removed[p.track])
                continue;
            std::size_t neighbors = 0, masked = 0;
            auto it = std::lower_bound(sorted.begin(), sorted.end(), p.x - radius,
                [](const auto& point, float x) { return point.x < x; });
            for (; it != sorted.end() && it->x <= p.x + radius; ++it)
                if (it->track != p.track && distanceSquared(*it, p) < radius * radius)
                {
                    ++neighbors;
                    masked += removed[it->track];
                }
            if (masked >= 2 && masked >= 0.3F * neighbors)
                removed[p.track] = 1;
        }
    }
}

void filterMasks(Tracks& tracks, std::span<const Photo> images, std::size_t width, std::size_t height, bool expand)
{
    if (std::none_of(images.begin(), images.end(), [](const Photo& image) { return !image.mask.empty(); }))
        return;
    const auto views = projections(tracks, images.size());
    std::vector<unsigned char> removed(tracks.size());
    for (std::size_t i = 0; i < images.size(); ++i)
    {
        if (images[i].mask.empty())
            continue;
        const auto mask = plamatch::loadGrayImage(images[i].mask);
        if (mask.width != width || mask.height != height)
            throw std::invalid_argument("photo mask dimensions differ from the source frame");
        for (const auto& p : views[i])
        {
            const auto x = static_cast<std::size_t>(p.x), y = static_cast<std::size_t>(p.y);
            if (x >= width || y >= height || mask.at(x, y) == 0.0F)
                removed[p.track] = 1;
        }
    }
    if (expand)
        expandSuppression(views, removed);
    retain(tracks, removed, false);
}
} // namespace

TrackBuilder::TrackBuilder(const FeatureViews& images) : images_(images)
{
    for (const auto& image : images_)
        sources_.emplace_back(image.get().keypoints.size(), missing);
}

std::size_t TrackBuilder::root(std::size_t index)
{
    while (parents_[index] != index)
    {
        parents_[index] = parents_[parents_[index]];
        index = parents_[index];
    }
    return index;
}

void TrackBuilder::connect(std::size_t first, std::size_t second, std::span<const plamatch::Match> matches)
{
    for (const auto& m : matches)
    {
        auto& a = sources_[first][m.first];
        auto& b = sources_[second][m.second];
        if (a == missing && b == missing)
        {
            a = b = parents_.size();
            parents_.push_back(a);
        }
        else if (a == missing)
            a = b;
        else if (b == missing)
            b = a;
        else
        {
            const auto l = root(a), r = root(b);
            parents_[std::max(l, r)] = std::min(l, r);
        }
    }
}

void TrackBuilder::finish(std::span<const Photo> photos, const PhotoOptions& options, PhotoResult& result)
{
    auto& tracks = result.input.tracks;
    tracks.resize(parents_.size());
    std::vector<std::size_t> counts(parents_.size());
    for (std::size_t i = 0; i < sources_.size(); ++i)
    {
        auto& rows = sources_[i];
        for (auto& id : rows)
            if (id != missing)
            {
                id = root(id);
                ++counts[id];
            }
        // Ambiguous projections are dropped as a group. The remaining
        // images can still supply a valid, unambiguous multi-view point.
        for (std::size_t row = 0; row < rows.size(); ++row)
        {
            const auto id = rows[row];
            if (id == missing || counts[id] != 1)
                continue;
            const auto& p = images_[i].get().keypoints[row];
            tracks[id].observations.push_back({0, i + 1, 0, {p.x + 0.5, p.y + 0.5}, p.scale, std::nullopt});
        }
        for (const auto id : rows)
            if (id != missing)
                counts[id] = 0;
    }
    std::erase_if(tracks, [](const TrackInput& track) { return track.observations.size() < 2; });
    if (options.filterStationary)
        result.removedStationary = std::erase_if(tracks, stationary);
    const auto& frame = images_.front().get();
    limitTracks(tracks, images_.size(), frame.width, frame.height, options.tiePointsPerImage);
    const auto before = tracks.size();
    filterMasks(tracks, photos, frame.width, frame.height, options.expandMasks);
    result.removedByMask = before - tracks.size();
    EntityId next = 0, observation = 0;
    for (auto& track : tracks)
    {
        track.id = ++next;
        for (auto& obs : track.observations)
        {
            obs.trackId = track.id;
            obs.id = ++observation;
        }
    }
}
} // namespace plasfm::photos
