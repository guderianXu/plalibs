#include <algorithm>
#include <cmath>
#include <future>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

#include "plamatch/hct.h"
#include "../benchmarks/scale_fixture.h"
#include "../src/sift/internal.h"
#include "../src/sift/matching.h"
#include "../src/sift/tiles.h"

namespace
{
    using namespace plamatch;
    namespace sd = sift_detail;

    void require(bool value, const char* message)
    {
        if (!value) throw std::logic_error(message);
    }

    std::uint64_t signature(const SiftFeatures& f)
    {
        scale_fixture::Hash hash;
        hash.features(f);
        return hash.value;
    }

    GrayImage texture(std::size_t w, std::size_t h)
    {
        GrayImage img{w, h, std::vector<float>(w * h)};
        std::mt19937 rng(521);
        for (auto& value : img.gray) value = 0.1f + (rng() % 100) * 0.0005f;
        for (int cy = 24; cy < int(h); cy += 48)
            for (int cx = 24; cx < int(w); cx += 48)
            {
                const auto sigma = 1.8 + (rng() % 80) * 0.1;
                for (int y = cy - 23; y <= std::min(cy + 23, int(h) - 1); ++y)
                    for (int x = cx - 23; x <= std::min(cx + 23, int(w) - 1); ++x)
                    {
                        const int dx = x - cx, dy = y - cy;
                        img.at(x, y) += static_cast<float>(0.7 * std::exp(-(dx * dx + dy * dy) / (2 * sigma * sigma)));
                    }
            }
        return img;
    }

    // Independently construct every full layer. Include the three temporary
    // layers for an independent full-octave scan, with no tile or band seams.
    void checkPyramid(std::size_t w, std::size_t h, int intervals, double sigma)
    {
        const auto input = texture(w, h);
        SiftOptions options;
        options.intervals = intervals;
        options.sigma = sigma;
        options.maxOctaves = 3;
        options.contrastThreshold = 0.01;
        const detail::CpuExtractionJob job(w, h, 1, {});
        const auto pyramid = sd::buildPyramid(input, options, nullptr, job);
        std::vector<float> scratch;
        auto* ring = w * h < 100000 ? nullptr : &scratch;
        auto base = detail::gaussianBlur(input, std::sqrt(sigma * sigma - 0.25), {}, ring);
        std::size_t layer = 0, point = 0;
        for (int octave = 0; octave < options.maxOctaves && base.width >= 16 && base.height >= 16; ++octave)
        {
            std::vector<GrayImage> full;
            full.push_back(std::move(base));
            for (int l = 1; l < intervals + 3; ++l)
            {
                const auto from = sigma * std::exp2(double(l - 1) / intervals);
                const auto to = sigma * std::exp2(double(l) / intervals);
                full.push_back(detail::gaussianBlur(full.back(), std::sqrt(to * to - from * from), {}, ring));
                if (l <= intervals)
                {
                    const auto& actual = pyramid.layers.at(layer++);
                    require(actual.width == full.back().width && actual.height == full.back().height &&
                            std::ranges::equal(actual.gray, full.back().gray), "incorrect retained Gaussian layer");
                }
            }
            std::vector<detail::GrayView> views(full.begin(), full.end());
            sd::Detections detected(intervals);
            sd::detectBand({views, 0}, sd::border, full[0].height - sd::border, options, {}, detected);
            for (const auto& c : sd::mergeDetections(detected))
            {
                const auto& d = pyramid.points.at(point);
                require(d.id == point++ && d.layer == std::size_t(octave * intervals + c.level - 1) &&
                        d.factor == std::ldexp(1., octave) && c.x == d.point.x && c.y == d.point.y &&
                        c.scale == d.point.scale && c.response == d.point.response && c.level == d.point.level,
                        "detection differs from whole octave");
            }
            base = detail::decimate(full[intervals], 2);
        }
        require(layer == pyramid.layers.size() && point == pyramid.points.size(), "extra pyramid output");
        if (w * h >= 2 * 1024 * 1024 && h > sd::bandHeight)
        {
            const auto bands = (h + sd::bandHeight - 1) / sd::bandHeight;
            const auto rows = (h + bands - 1) / bands;
            const auto nearBoundary = [&](const sd::Detection& d)
            {
                return d.factor == 1 && std::abs(d.point.y - rows) < sd::detectionHalo;
            };
            require(std::any_of(pyramid.points.begin(), pyramid.points.end(), nearBoundary), "missing band test features");
        }
        if (w >= 1024 && w * h >= 2 * 1024 * 1024 && intervals == 3)
        {
            const auto crossesColumn = [](const sd::Detection& d)
            {
                return d.factor == 1 && std::abs(d.point.x - 256) < sd::detectionHalo;
            };
            require(std::any_of(pyramid.points.begin(), pyramid.points.end(), crossesColumn), "missing tile test features");
        }
    }

    void checkMerge()
    {
        sd::Detections blocks(17);
        std::mt19937 random(715);
        for (int i = 0; i < 5000; ++i)
        {
            const auto x = 10. + (random() % 7100) / 100.;
            const auto y = 10. + (random() % 4000) / 100.;
            blocks[random() % blocks.size()].push_back({x, y, 2, 0.1, 1 + int(random() % 3)});
        }
        // A duplicate just across an integer boundary must still be removed.
        blocks[8].push_back({12., 60.00001, 2, 0.5, 2});
        blocks[1].push_back({12., 59.99999, 2, 0.5, 2});
        const auto reference = sd::mergeDetections(blocks);
        std::reverse(blocks.begin(), blocks.end());
        const auto actual = sd::mergeDetections(blocks, 70, 3);
        const auto same = [](const auto& a, const auto& b)
        {
            return a.level == b.level && a.y == b.y && a.x == b.x && a.response == b.response && a.scale == b.scale;
        };
        require(std::ranges::equal(reference, actual, same), "refined order or cross-row deduplication");
    }

    void checkSelection(bool root)
    {
        const auto image = scale_fixture::scene(257);
        auto mask = image;
        for (std::size_t y = 0; y < mask.height; ++y)
            for (std::size_t x = 0; x < mask.width; ++x) mask.at(x, y) = x < 103 ? 0.f : 1.f;
        SiftOptions options;
        options.rootSift = root;
        options.maxKeypoints = 0;
        const auto raw = extractSift(image, options);
        auto reference = raw;
        reference.keypoints.clear();
        reference.descriptors.clear();
        std::size_t split = 0;
        for (std::size_t i = 0; i < raw.keypoints.size(); ++i)
        {
            auto p = raw.keypoints[i];
            if (detail::sampleBilinear(mask, p.x, p.y) == 0) continue;
            if (p.sourceId == i) p.sourceId = reference.keypoints.size();
            else
            {
                require(!reference.keypoints.empty(), "orphan orientation");
                p.sourceId = reference.keypoints.back().sourceId;
                split = reference.keypoints.size();
            }
            reference.keypoints.push_back(p);
            reference.descriptors.push_back(raw.descriptors[i]);
        }
        require(split && reference.keypoints.size() < raw.keypoints.size(), "mask or multi-orientation fixture");
        for (std::size_t limit : {std::size_t{0}, std::size_t{1}, std::size_t{53}, split, raw.keypoints.size()})
        {
            options.maxKeypoints = limit;
            const auto result = extractSift(image, options, &mask);
            auto expected = reference;
            if (limit && limit < expected.keypoints.size())
            {
                expected.keypoints.resize(limit);
                expected.descriptors.resize(limit);
            }
            require(result.rootSift == root && signature(result) == signature(expected),
                    "capped rows differ from the stable masked prefix");
        }
    }

    void checkExact(std::size_t na, std::size_t nb)
    {
        std::mt19937 generator(818);
        const auto make = [&](std::size_t n)
        {
            SiftFeatures f{32, 32, false, {}, {}};
            for (std::size_t i = 0; i < n; ++i)
            {
                f.keypoints.push_back({1, 1, 1, 0, 1, i, i});
                for (auto& x : f.descriptors.emplace_back()) x = (generator() % 65536) * 0.0000011f;
            }
            if (n > 1) f.descriptors.back() = f.descriptors.front();
            return f;
        };
        const auto a = make(na), b = make(nb);
        std::vector<sd::Nearest> expectedA(na), expectedB(nb);
        for (std::size_t i = 0; i < na; ++i)
            for (std::size_t j = 0; j < nb; ++j)
            {
                double squared = 0;
                for (std::size_t k = 0; k < 128; ++k)
                {
                    const double delta = double(a.descriptors[i][k]) - b.descriptors[j][k];
                    squared += delta * delta;
                }
                expectedA[i].update(j, squared);
                expectedB[j].update(i, squared);
            }
        const auto same = [](const sd::Nearest& x, const sd::Nearest& y)
        {
            return x.index == y.index && x.best == y.best && x.second == y.second;
        };
        for (bool mutual : {false, true})
        {
            MatchOptions match;
            match.mutual = mutual;
            std::vector<sd::Nearest> reverse(mutual ? nb : 0);
            const auto forward = sd::search(a, b, match, reverse);
            require(std::ranges::equal(expectedA, forward, same), "forward nearest pair changed");
            if (mutual) require(std::ranges::equal(expectedB, reverse, same), "reverse nearest pair changed");
        }
    }

    void checkIndexed()
    {
        std::mt19937 generator(81193);
        const auto make = [&](std::size_t n)
        {
            SiftFeatures f{32, 32, false, {}, {}};
            for (std::size_t i = 0; i < n; ++i)
            {
                f.keypoints.push_back({1, 1, 1, 0, 1, i, i});
                auto& row = f.descriptors.emplace_back();
                for (auto& x : row) x = (generator() % 4096) * 0.000013F;
                if (i % 13 == 1) row = f.descriptors[i - 1];
                if (i % 17 == 0) row.fill(0.03F);
            }
            return f;
        };
        const auto a = make(577), b = make(769);
        for (std::size_t checks : {16, 17, 31, 32, 33, 64, 127, 128, 255, 512})
        {
            MatchOptions options;
            options.siftChecks = checks;
            std::vector<sd::Nearest> reverse(b.descriptors.size());
            const auto forward = sd::search(a, b, options, reverse);
            // Small query batches use scalar leaf scans. Rebuilding the same
            // target tree preserves its split order and the exact visit budget.
            options.mutual = false;
            const auto check = [&](const auto& queries, const auto& targets, const auto& results)
            {
                const auto& rows = queries.descriptors;
                for (std::size_t first = 0; first < rows.size(); first += 31)
                {
                    const auto end = std::min(rows.size(), first + 31);
                    SiftFeatures part{32, 32, false, {}, {}};
                    part.keypoints.assign(queries.keypoints.begin() + first, queries.keypoints.begin() + end);
                    for (auto& point : part.keypoints) point.sourceId -= first;
                    part.descriptors.assign(rows.begin() + first, rows.begin() + end);
                    std::vector<sd::Nearest> unused;
                    const auto reference = sd::search(part, targets, options, unused);
                    require(reference.size() == end - first, "indexed query count");
                    for (std::size_t i = first; i < end; ++i)
                    {
                        const auto& x = results[i];
                        const auto& y = reference[i - first];
                        require(x.index == y.index && x.best == y.best && x.second == y.second,
                                "indexed search changed the nearest rows or distances");
                    }
                }
            };
            check(a, b, forward);
            check(b, a, reverse);
        }
    }

    void checkDescriptorValidation()
    {
        SiftFeatures f{16, 16, false, {{1, 1, 1, 0, 1, 0, 0}}, {SiftDescriptor{}}};
        auto& row = f.descriptors[0];
        row.fill(1.00001F);
        row[15] = -0.f;
        f.validate();
        for (int k : {0, 15, 16, 63, 64, 126, 127})
            for (float invalid : {-0.000001F, std::nextafter(1.00001F, 2.f),
                                  std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()})
            {
                row[k] = invalid;
                bool rejected = false;
                try { f.validate(); }
                catch (const std::invalid_argument&) { rejected = true; }
                require(rejected, "invalid descriptor passed vector validation");
                row[k] = 0;
            }
    }

    void checkRefinementWindow()
    {
        // The Hessian needs one neighbour on each side of a refinement.
        // A move to either artificial edge must trigger the full-window pass.
        sd::RefinementWindow window{48, 336};
        const sd::RollingTile<sd::Tile::shortRows> tile{{384, 2048, 416, 192, nullptr}, &window};
        constexpr int seed = 512, halo = sd::Tile::shortHalo;
        require(tile.covers(48, seed - halo + 1, seed) && tile.covers(335, seed + halo - 1, seed) &&
                !window.retry, "valid short-window refinement rejected");
        for (const auto [x, y] : {std::pair{47, seed}, {336, seed}, {128, seed - halo}, {128, seed + halo}})
        {
            window.retry = false;
            require(!tile.covers(x, y, seed) && window.retry, "missing full-window retry");
            require(tile.covers(128, seed, seed) && window.retry, "later refinement cleared a pending retry");
        }
    }

    void checkInputValidation()
    {
        constexpr std::size_t w = 1537, h = 1371;
        GrayImage a{w, h, std::vector<float>(w * h, 0.5f)};
        SiftOptions options;
        options.maxOctaves = 1;
        // Include both clipped borders, a tile boundary and the final SIMD tail.
        constexpr std::size_t positions[]{0, w - 1, w * 600 + 256, w * (h - 1), w * h - 1};
        constexpr float inf = std::numeric_limits<float>::infinity();
        const float values[]{-0.01f, inf, -inf, 1.01f, std::numeric_limits<float>::quiet_NaN()};
        for (std::size_t i = 0; i < std::size(positions); ++i)
        {
            const auto k = positions[i];
            a.gray[k] = values[i];
            bool caught = false;
            try { (void)extractSift(a, options); }
            catch (const std::invalid_argument&) { caught = true; }
            require(caught, "invalid grayscale value reached a filter");
            a.gray[k] = 0.5f;
        }
        require(extractSift(a, options).keypoints.empty(), "workspace unusable after failed validation");
    }

    void checkExactTies()
    {
        // Split identical nearest neighbours across query tiles and workers.
        // A duplicate best is also the runner-up, so the ratio test must fail.
        SiftFeatures a{32, 32, false, {}, {}};
        for (std::size_t i = 0; i < 1057; ++i)
        {
            a.keypoints.push_back({1, 1, 1, 0, 1, i, i});
            a.descriptors.emplace_back()[i % 128] = 1;
        }
        auto b = a;
        b.keypoints.resize(515);
        b.descriptors.resize(515);
        std::vector<sd::Nearest> reverse(b.descriptors.size());
        const auto forward = sd::search(a, b, {}, reverse);
        for (const auto* rows : std::array<const std::vector<sd::Nearest>*, 2>{&forward, &reverse})
            for (std::size_t i = 0; i < rows->size(); ++i)
            {
                const auto& next = (*rows)[i];
                require(next.index == i % 128 && next.best == 0 && next.second == 0,
                        "equal distances changed the top two or first-hit index");
            }
        require(matchSift(a, b).matches.empty(), "identical runner-up passed ratio test");
    }

    void checkCacheAndConcurrency()
    {
        constexpr std::size_t MiB = 1024 * 1024;
        const auto old = setSiftWorkspaceCacheLimit(0);
        clearHctWorkspaceCache();
        const auto a = scale_fixture::scene(513);
        const auto b = texture(359, 201);
        SiftOptions root;
        root.rootSift = true;
        const auto ha = signature(extractSift(a)), hb = signature(extractSift(b, root));
        require(clearSiftWorkspaceCache() == 0, "disabled SIFT cache retained data");
        require(setSiftWorkspaceCacheLimit(24 * MiB) == 0, "lost cache limit");
        std::vector<std::future<void>> jobs;
        for (int i = 0; i < 6; ++i)
            jobs.push_back(std::async(std::launch::async, [&, i]
            {
                if ((i & 1) == 0) require(signature(extractSift(a)) == ha, "concurrent SIFT");
                else require(signature(extractSift(b, root)) == hb, "concurrent RootSIFT");
                if (i == 1) clearSiftWorkspaceCache();
            }));
        for (auto& job : jobs) job.get();
        require(clearHctWorkspaceCache() == 0, "SIFT retained memory in the HCT cache");
        require(clearSiftWorkspaceCache() <= 24 * MiB && clearSiftWorkspaceCache() == 0, "idle SIFT budget");
        setSiftWorkspaceCacheLimit(old);
        std::stop_source stop;
        root.execution.cancellation = stop.get_token();
        stop.request_stop();
        bool cancelled = false;
        try { (void)extractSift(b, root); }
        catch (const std::runtime_error&) { cancelled = true; }
        require(cancelled && signature(extractSift(a)) == ha, "cancellation or retry");
    }

    void checkTileReuse()
    {
        // Exercise the same scratch area first with an odd tail and then
        // with complete columns. A mask can remove part of a tile or a
        // detector that moved across its original tile boundary.
        const auto image = texture(1537, 1371);
        const auto other = texture(1536, 1371);
        auto mask = other;
        for (std::size_t y = 0; y < mask.height; ++y)
            for (std::size_t x = 0; x < mask.width; ++x)
                mask.at(x, y) = x % 512 < 256 && (x + y) % 53 < 30 ? 1.f : 0.f;
        SiftOptions options;
        options.maxKeypoints = 191;
        options.contrastThreshold = 0.01;
        const auto extract = [&](bool root)
        {
            auto local = options;
            local.rootSift = root;
            local.sigma = root ? 1.2 : 1.6;
            const auto features = extractSift(root ? other : image, local, root ? &mask : nullptr);
            require(features.keypoints.size() == local.maxKeypoints, "tile reuse fixture has too few features");
            return signature(features);
        };
        const auto ordinary = extract(false);
        const auto masked = extract(true);
        std::vector<std::future<std::uint64_t>> jobs;
        for (int i = 0; i < 4; ++i) jobs.push_back(std::async(std::launch::async, extract, bool(i % 2)));
        for (std::size_t i = 0; i < jobs.size(); ++i)
            require(jobs[i].get() == (i % 2 ? masked : ordinary), "concurrent large-image output changed");
    }
}

int main()
{
    try
    {
        checkPyramid(71, 59, 8, 0.8);
        checkPyramid(521, 4097, 3, 1.6);
        checkPyramid(1031, 2049, 1, 4.0);
        // Three trailing columns, a partial vector and multiple ring wraps.
        checkPyramid(1283, 2051, 3, 0.8);
        // The rolling window needs exactly 128 and 129 rows, respectively.
        checkPyramid(1537, 1371, 3, 1.64);
        checkPyramid(1537, 1371, 3, 1.65);
        checkPyramid(1589, 1341, 3, 2.0);
        // Both the input and its odd-sized decimation use large-image detection.
        checkPyramid(3073, 2753, 3, 1.6);
        checkMerge();
        for (const bool root : {false, true}) checkSelection(root);
        for (std::size_t n : {7, 8, 31, 32, 33, 65, 769}) checkExact(n, 533);
        checkExact(557, 7);
        checkExact(131, 8);
        checkExact(1031, 1052);
        checkDescriptorValidation();
        checkRefinementWindow();
        checkInputValidation();
        checkExactTies();
        checkIndexed();
        checkCacheAndConcurrency();
        checkTileReuse();
        std::cout << "SIFT CPU layers, bands, selection, exact and indexed search, and concurrency passed\n";
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
