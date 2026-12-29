#include "guided_internal.h"
#include "index.h"
#include "../common.h"
#include "../parallel_rows.h"
#include "../geometry_fit.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <tuple>

namespace plamatch
{
    namespace
    {
        using geometry_detail::Matrix;
        using geometry_detail::Point;
        using geometry_detail::Pair;

        // HCT's public pixel centres are zero-based. Cell boundaries and
        // projection fitting here are measured from the top-left image corner.
        Point position(const Keypoint& p)
        {
            return {p.x + 0.5, p.y + 0.5};
        }

        struct Grid
        {
            std::size_t step, columns, rows;

            Grid(std::size_t step, std::size_t columns, std::size_t rows) : step(step), columns(columns), rows(rows) {}

            Grid(const HctFeatures& f, double density)
            {
                const auto spacing = std::sqrt(double(f.width) * double(f.height) * density /
                                               f.keypoints.size() / std::numbers::pi);
                if (!std::isfinite(spacing) || spacing >= double(std::numeric_limits<int>::max()))
                    throw std::invalid_argument("unsupported guided HCT grid size");
                step = std::max<std::size_t>(1, static_cast<std::size_t>(spacing));
                columns = 1 + (f.width - 1) / step;
                rows = 1 + (f.height - 1) / step;
                if (detail::checkedProduct(columns, rows) > 10'000'000)
                    throw std::invalid_argument("guided HCT grid exceeds storage limit");
            }

            std::size_t cell(Point p) const
            {
                const auto x = static_cast<std::size_t>(static_cast<float>(p.x) / static_cast<float>(step));
                const auto y = static_cast<std::size_t>(static_cast<float>(p.y) / static_cast<float>(step));
                return std::min(y, rows - 1) * columns + std::min(x, columns - 1);
            }

            Point centre(std::size_t i) const
            {
                return {double(step) * (double(i % columns) + 0.5), double(step) * (double(i / columns) + 0.5)};
            }
        };

        Point project(const Matrix& h, Point p)
        {
            const double w = h[6] * p.x + h[7] * p.y + h[8];
            if (w == 0)
                return {-1, -1};
            return {(h[0] * p.x + h[1] * p.y + h[2]) / w, (h[3] * p.x + h[4] * p.y + h[5]) / w};
        }

        // A global four-point map is only needed outside the supported seed neighbourhoods.
        std::optional<Matrix> globalMap(std::span<const Pair> seeds, const HctFeatures& target,
                                        const ExecutionOptions& execution)
        {
            GeometryOptions options;
            options.model = GeometryModel::Homography;
            const auto gate = std::max(10.0, std::floor(std::sqrt(double(target.width) * double(target.height) *
                                              16.0 / target.keypoints.size() / std::numbers::pi) * 0.1));
            std::optional<Matrix> best;
            std::size_t support = 3;
            hct_detail::BatchRandom random;
            for (int iteration = 0; iteration < 1000 && support < seeds.size(); ++iteration)
            {
                detail::checkCancelled(execution);
                std::array<std::size_t, 4> sample{};
                for (auto it = sample.begin(); it != sample.end(); ++it)
                {
                    do
                        *it = random.next() % seeds.size();
                    while (std::find(sample.begin(), it, *it) != it);
                }
                const auto model = geometry_detail::fit(seeds, sample, options);
                if (!model)
                    continue;
                std::size_t count = 0;
                for (const auto& pair : seeds)
                {
                    const auto p = project(model->pixelMatrix, pair.a);
                    const auto dx = p.x - pair.b.x, dy = p.y - pair.b.y;
                    count += dx * dx + dy * dy < gate * gate;
                }
                if (count > support)
                {
                    support = count;
                    best = model->pixelMatrix;
                }
            }
            return best;
        }

        std::vector<Point> predictions(const HctFeatures& to, const Grid& grid,
                                       std::span<const Pair> seeds, const ExecutionOptions& execution)
        {
            std::vector<std::array<float, 2>> sums(grid.columns * grid.rows);
            std::vector<std::size_t> counts(sums.size());
            for (const auto& seed : seeds)
            {
                const auto cell = grid.cell(seed.a);
                ++counts[cell];
                sums[cell][0] += static_cast<float>(seed.b.x);
                sums[cell][1] += static_cast<float>(seed.b.y);
            }
            const auto nearest = hct_detail::nearestSeedCells(counts, grid.columns);
            std::vector<Point> output(sums.size(), {-1, -1});
            const auto map = std::find(nearest.begin(), nearest.end(), sums.size()) == nearest.end()
                ? std::optional<Matrix>{} : globalMap(seeds, to, execution);
            for (std::size_t i = 0; i < sums.size(); ++i)
            {
                const auto n = nearest[i];
                if (n < sums.size())
                {
                    output[i] = {sums[n][0] / static_cast<float>(counts[n]),
                                 sums[n][1] / static_cast<float>(counts[n])};
                }
                else if (map)
                {
                    const auto p = project(*map, grid.centre(i));
                    const float x = static_cast<float>(p.x), y = static_cast<float>(p.y);
                    if (x >= 0 && y >= 0 && x < to.width && y < to.height)
                        output[i] = {x, y};
                }
            }
            return output;
        }

        void search(const GuidedHctIndex& query, const GuidedHctIndex& target,
                    std::span<const Pair> seeds, bool forward, const MatchOptions& options,
                    std::vector<Match>& matches)
        {
            const auto& a = query.detail;
            const auto& b = target.detail;
            const Grid source(query.seeds.features(), 16), destination(b, 512);
            const auto projected = predictions(target.seeds.features(), source, seeds,
                                                options.execution);
            const auto area = destination.rows * destination.columns;
            std::vector<std::vector<std::size_t>> cells(area * 2);
            for (std::size_t i = 0; i < b.keypoints.size(); ++i)
            {
                const auto& p = b.keypoints[i];
                cells[destination.cell(position(p)) + (p.polarity > 0 ? area : 0)].push_back(i);
            }
            // Each worker gathers candidates privately. Concatenate in query
            // order so the bidirectional union and all tie breaks are reproducible.
            const auto workers = detail::searchWorkers(a.keypoints.size(), std::min<std::size_t>(b.keypoints.size(), 1024));
            std::vector<std::vector<Match>> results(workers);
            detail::parallelRows(a.keypoints.size(), workers, [&](std::size_t worker, std::size_t begin, std::size_t end)
            {
                for (std::size_t i = begin; i < end; ++i)
                {
                    detail::checkCancelled(options.execution);
                    const auto& p = a.keypoints[i];
                    const auto location = projected[source.cell(position(p))];
                    if (!(location.x >= 0 && location.y >= 0))
                        continue;
                    const auto centre = destination.cell(location);
                    const auto x = centre % destination.columns, y = centre / destination.columns;
                    const auto offset = p.polarity > 0 ? area : 0;
                    std::size_t visited = 0, selected = 0;
                    unsigned best = 999, second = 999;
                    for (auto row = y ? y - 1 : 0; row < std::min(y + 2, destination.rows); ++row)
                        for (auto col = x ? x - 1 : 0; col < std::min(x + 2, destination.columns); ++col)
                        {
                            const auto& bucket = cells[offset + row * destination.columns + col];
                            visited += bucket.size();
                            for (const auto j : bucket)
                            {
                                const auto distance = hammingDistance(a.descriptors[i], b.descriptors[j]);
                                if (distance < best)
                                {
                                    second = best;
                                    best = distance;
                                    selected = j;
                                }
                                else
                                    second = std::min(second, distance);
                            }
                        }
                    // Equal best distances always fail this test; no within-cell ordering is needed.
                    if (visited >= 256 && best < options.ratio * second)
                    {
                        auto left = forward ? i : selected, right = forward ? selected : i;
                        results[worker].push_back({left, right, double(best), left, right, double(best) / second});
                    }
                }
            });
            for (const auto& part : results)
                matches.insert(matches.end(), part.begin(), part.end());
        }
    } // namespace

#if defined(PLAMATCH_HAS_PLAMATRIX)
    hct_detail::GuidedLayout hct_detail::layoutGuided(const GuidedHctIndex& image, const ExecutionOptions& execution)
    {
        const auto& f = image.detail;
        const Grid source(image.seeds.features(), 16), destination(f, 512);
        const auto area = destination.rows * destination.columns;
        const auto bucket = [&](const Keypoint& p)
        {
            return destination.cell(position(p)) + (p.polarity > 0 ? area : 0);
        };
        GuidedLayout layout;
        layout.sourceStep = source.step;
        layout.sourceColumns = source.columns;
        layout.targetStep = destination.step;
        layout.targetColumns = destination.columns;
        layout.targetRows = destination.rows;
        layout.used.resize(source.columns * source.rows);
        layout.starts.resize(2 * area + 1);
        for (const auto& p : f.keypoints) ++layout.starts[bucket(p) + 1];
        std::partial_sum(layout.starts.begin(), layout.starts.end(), layout.starts.begin());
        auto next = layout.starts;
        layout.rows.resize(f.keypoints.size());
        layout.sourceCells.reserve(f.keypoints.size() + layout.starts.size());
        layout.sourceCells.resize(f.keypoints.size());
        for (std::size_t i = 0; i < f.keypoints.size(); ++i)
        {
            if (i % 4096 == 0) detail::checkCancelled(execution);
            const auto& p = f.keypoints[i];
            const auto packed = next[bucket(p)]++;
            layout.rows[packed] = static_cast<std::int32_t>(i);
            const auto code = source.cell(position(p));
            layout.used[code] = 1;
            layout.sourceCells[packed] = static_cast<std::int32_t>(2 * code + (p.polarity > 0));
        }
        return layout;
    }

#ifdef PLAMATRIX_TENSOR_HCT_GRID_API
    // The AABB traversal has an order-dependent equal-distance rule. Only
    // ambiguous empty cells need that traversal. Unique neighbors are chosen
    // on the device. Unused cells never require a fallback homography.
    hct_detail::GuidedPlan hct_detail::gridGuided(const GuidedHctIndex& target, const GuidedLayout& from,
        const GuidedLayout& to, std::span<const Pair> seeds, const ExecutionOptions& execution)
    {
        GuidedPlan plan;
        const int columns = int(from.sourceColumns), rows = int(from.used.size() / from.sourceColumns);
        plan.grid = {columns, int(from.sourceStep), int(to.targetColumns), int(to.targetRows), int(to.targetStep),
                     float(target.detail.width), float(target.detail.height)};
        auto& cells = plan.cells;
        cells.resize(from.used.size());
        std::vector<std::size_t> counts(cells.size());
        const Grid source{from.sourceStep, from.sourceColumns, std::size_t(rows)};
        // Preserve the binary32 addition order, including repeated orientations.
        for (const auto& pair : seeds)
        {
            const auto i = source.cell(pair.a);
            auto& sum = cells[i];
            sum[0] += float(pair.b.x);
            sum[1] += float(pair.b.y);
            ++counts[i];
        }
        std::vector<unsigned char> ties(cells.size());
        bool ambiguous = false, fallback = false;
        for (int i = 0; i < int(cells.size()); ++i)
        {
            if ((i & 4095) == 0) detail::checkCancelled(execution);
            cells[i][2] = float(counts[i]);
            if (counts[i] || !from.used[i]) continue;
            const int x = i % columns, y = i / columns;
            int best = 17, winners = 0;
            for (int dy = std::max(-4, -y); dy <= std::min(4, rows - y - 1); ++dy)
            {
                if (dy * dy > best) continue;
                for (int dx = std::max(-4, -x); dx <= std::min(4, columns - x - 1); ++dx)
                {
                    const int d = dx * dx + dy * dy;
                    if (d > 16 || d > best || !counts[i + dy * columns + dx]) continue;
                    winners = d < best ? 1 : winners + 1;
                    best = d;
                }
            }
            if (!winners) fallback = true;
            if (winners > 1)
            {
                ties[i] = 1;
                ambiguous = true;
            }
        }
        if (ambiguous)
        {
            const auto nearest = nearestSeedCells(counts, from.sourceColumns, ties);
            for (std::size_t i = 0; i < cells.size(); ++i)
                if (ties[i]) cells[i][3] = float(nearest[i] + 1);
        }
        if (fallback)
        {
            if (const auto map = globalMap(seeds, target.seeds.features(), execution))
                std::copy(map->begin(), map->end(), plan.grid.homography);
        }
        return plan;
    }
#endif

    hct_detail::GuidedRanges hct_detail::planGuided(const GuidedHctIndex& query, const GuidedHctIndex& target,
        const GuidedLayout& from, const GuidedLayout& to, std::span<const Pair> seeds, const ExecutionOptions& execution)
    {
        const Grid source(query.seeds.features(), 16), destination(target.detail, 512);
        const auto projected = predictions(target.seeds.features(), source, seeds, execution);
        const auto area = destination.rows * destination.columns;
        // One prediction per source cell, with separate target spans for each polarity.
        GuidedRanges windows(2 * projected.size());
        for (std::size_t i = 0; i < projected.size(); ++i)
        {
            if (i % 4096 == 0) detail::checkCancelled(execution);
            const auto location = projected[i];
            if (!(location.x >= 0 && location.y >= 0)) continue;
            const auto centre = destination.cell(location);
            const auto x = centre % destination.columns, y = centre / destination.columns;
            int k = 0;
            for (auto row = y ? y - 1 : 0; row < std::min(y + 2, destination.rows); ++row)
            {
                const auto first = row * destination.columns + (x ? x - 1 : 0);
                const auto last = row * destination.columns + std::min(x + 2, destination.columns);
                windows[2*i][k] = to.starts[first];
                windows[2*i+1][k++] = to.starts[area + first];
                windows[2*i][k] = to.starts[last];
                windows[2*i+1][k++] = to.starts[area + last];
            }
        }
        GuidedRanges ranges;
        ranges.reserve(from.sourceCells.size());
        for (auto cell : from.sourceCells) ranges.push_back(windows[cell]);
        return ranges;
    }
#endif

    void hct_detail::mergeGuided(MatchResult& out)
    {
        out.directionalCount = out.matches.size();
        const auto key = [](const Match& m) { return std::pair{m.first, m.second}; };
        std::stable_sort(out.matches.begin(), out.matches.end(),
                         [&](const Match& a, const Match& b) { return key(a) < key(b); });
        out.matches.erase(std::unique(out.matches.begin(), out.matches.end(),
                                      [&](const Match& a, const Match& b) { return key(a) == key(b); }),
                          out.matches.end());
        out.beforeLocalFilter = out.matches.size();
    }

    namespace
    {
        void validateGuided(const GuidedHctIndex& image)
        {
            image.detail.validate();
            const auto& seeds = image.seeds.features();
            if (seeds.width != image.detail.width || seeds.height != image.detail.height)
                throw std::invalid_argument("seed and detail image dimensions differ");
        }

        GuidedHctResult matchHost(const GuidedHctIndex& first, const GuidedHctIndex& second,
                                  const MatchOptions& options)
        {
            GuidedHctResult result;
            result.seeds = matchHct(first.seeds, second.seeds, options);
            auto& out = result.expanded;
            if (result.seeds.matches.size() < 10 || first.detail.keypoints.empty() || second.detail.keypoints.empty())
                return result;
            std::vector<Pair> seeds;
            for (const auto& m : result.seeds.matches)
                seeds.push_back({position(first.seeds.features().keypoints[m.first]),
                                 position(second.seeds.features().keypoints[m.second])});
            search(first, second, seeds, true, options, out.matches);
            for (auto& seed : seeds) std::swap(seed.a, seed.b);
            search(second, first, seeds, false, options, out.matches);
            detail::checkCancelled(options.execution);
            hct_detail::mergeGuided(out);
            if (options.localConsistency)
                out.matches = hct_detail::filterLocal(first.detail, second.detail, out.matches, options.execution);
            detail::checkCancelled(options.execution);
            return result;
        }
    }

    GuidedHctResult matchGuidedHct(const GuidedHctIndex& first, const GuidedHctIndex& second,
                                    const MatchOptions& options)
    {
        detail::checkCancelled(options.execution);
        validateGuided(first);
        if (&first != &second) validateGuided(second);
#if defined(PLAMATCH_HAS_PLAMATRIX)
        if (options.execution.execution != Execution::Cpu)
        {
            const GuidedHctIndex* images[]{&first, &second};
            const std::array<std::size_t, 2> pairs[]{{0, 1}};
            auto results = hct_detail::matchTensorPairs(images, pairs, options, 1);
            return std::move(results.front());
        }
#endif
        return matchHost(first, second, options);
    }

    std::vector<GuidedHctResult> matchGuidedHctBatch(std::span<const GuidedHctIndex> images,
        std::span<const std::array<std::size_t, 2>> pairs, const MatchOptions& options, std::size_t maxInFlight)
    {
        detail::checkCancelled(options.execution);
        detail::validateRatio(options.ratio);
        if (!maxInFlight || maxInFlight > 16)
            throw std::invalid_argument("guided batch maxInFlight must be in [1,16]");
        if (pairs.empty()) return {};
        std::vector<const GuidedHctIndex*> inputs(images.size());
        for (const auto& pair : pairs)
            for (const auto i : pair)
            {
                if (i >= images.size()) throw std::out_of_range("guided batch image index");
                if (inputs[i]) continue;
                detail::checkCancelled(options.execution);
                validateGuided(images[i]);
                inputs[i] = &images[i];
            }
#if defined(PLAMATCH_HAS_PLAMATRIX)
        if (options.execution.execution != Execution::Cpu)
            return hct_detail::matchTensorPairs(inputs, pairs, options, maxInFlight);
#endif
        std::vector<GuidedHctResult> results;
        results.reserve(pairs.size());
        for (auto [a, b] : pairs) results.push_back(matchHost(images[a], images[b], options));
        return results;
    }
} // namespace plamatch
