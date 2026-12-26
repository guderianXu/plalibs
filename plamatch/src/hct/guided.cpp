#include "guided_internal.h"
#include "index.h"
#include "../common.h"
#include "../parallel_rows.h"
#include "../geometry_fit.h"

#include <algorithm>
#include <cmath>
#include <numbers>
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

    GuidedHctResult matchGuidedHct(const GuidedHctIndex& first, const GuidedHctIndex& second,
                                    const MatchOptions& options)
    {
        if (options.execution.execution != Execution::Cpu)
            throw std::invalid_argument("guided HCT currently requires CPU execution");
        detail::checkCancelled(options.execution);
        for (const auto* image : {&first, &second})
        {
            image->detail.validate();
            const auto& seeds = image->seeds.features();
            if (seeds.width != image->detail.width || seeds.height != image->detail.height)
                throw std::invalid_argument("seed and detail image dimensions differ");
        }
        GuidedHctResult result;
        result.seeds = matchHct(first.seeds, second.seeds, options);
        if (result.seeds.matches.size() < 10 || first.detail.keypoints.empty() || second.detail.keypoints.empty())
            return result;
        std::vector<Pair> seeds;
        for (const auto& m : result.seeds.matches)
            seeds.push_back({position(first.seeds.features().keypoints[m.first]),
                             position(second.seeds.features().keypoints[m.second])});
        auto& out = result.expanded;
        search(first, second, seeds, true, options, out.matches);
        for (auto& seed : seeds)
            std::swap(seed.a, seed.b);
        search(second, first, seeds, false, options, out.matches);
        out.directionalCount = out.matches.size();
        const auto key = [](const Match& m) { return std::pair{m.first, m.second}; };
        std::stable_sort(out.matches.begin(), out.matches.end(),
                         [&](const Match& a, const Match& b) { return key(a) < key(b); });
        out.matches.erase(std::unique(out.matches.begin(), out.matches.end(),
                                      [&](const Match& a, const Match& b) { return key(a) == key(b); }),
                          out.matches.end());
        out.beforeLocalFilter = out.matches.size();
        if (options.localConsistency)
            out.matches = hct_detail::filterLocal(first.detail, second.detail, out.matches, options.execution);
        return result;
    }
} // namespace plamatch
