#include "plamatch/guided_hct.h"

#include <algorithm>
#include <cmath>
#include <future>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string_view>

namespace
{
    void check(bool value, const char* message)
    {
        if (!value)
            throw std::runtime_error(message);
    }

    plamatch::GrayImage texture()
    {
        plamatch::GrayImage image{480, 384, {}};
        image.gray.resize(image.width * image.height);
        std::mt19937 rng(27);
        for (std::size_t y = 0; y < image.height; y += 4)
            for (std::size_t x = 0; x < image.width; x += 4)
            {
                const float value = static_cast<float>(rng() & 255U) / 255;
                for (std::size_t i = y; i < y + 4; ++i)
                    for (std::size_t j = x; j < x + 4; ++j)
                        image.at(j, i) = value;
            }
        return image;
    }

    void checkUnavailable()
    {
        using namespace plamatch;
        const auto image = texture();
        GuidedHctBuilder builder;
        const auto a = builder.extract(image);
        GuidedHctOptions extraction;
        extraction.execution = Execution::PlaMatrixGpu;
        MatchOptions matching;
        matching.execution.execution = extraction.execution;
        try { (void)builder.extract(image, extraction); throw std::logic_error("GPU extraction silently fell back"); }
        catch (const std::runtime_error&) {}
        try { (void)matchGuidedHct(a, a, matching); throw std::logic_error("GPU match silently fell back"); }
        catch (const std::runtime_error&) {}
    }

    void same(const plamatch::GuidedHctResult& expected, const plamatch::GuidedHctResult& actual)
    {
        const auto compare = [](const auto& a, const auto& b)
        {
            check(a.directionalCount == b.directionalCount && a.beforeLocalFilter == b.beforeLocalFilter &&
                  a.matches.size() == b.matches.size() && a.execution == b.execution, "batch counters");
            for (std::size_t i = 0; i < a.matches.size(); ++i)
            {
                const auto& x = a.matches[i];
                const auto& y = b.matches[i];
                check(x.first == y.first && x.second == y.second && x.firstDescriptor == y.firstDescriptor &&
                      x.secondDescriptor == y.secondDescriptor && x.distance == y.distance && x.ratio == y.ratio,
                      "batch changed correspondence, order or quality");
            }
        };
        compare(expected.seeds, actual.seeds);
        compare(expected.expanded, actual.expanded);
    }

    void checkBatch(plamatch::GuidedHctIndex a, plamatch::GuidedHctIndex b, plamatch::GuidedHctIndex flat,
                    plamatch::MatchOptions matching)
    {
        using namespace plamatch;
        const std::array<std::size_t, 2> edges[]{{0, 1}, {0, 2}, {1, 0}, {0, 0}, {0, 1}};
        GuidedHctIndex images[]{std::move(a), std::move(b), std::move(flat)};
        const auto run = [&](std::size_t depth) { return matchGuidedHctBatch(images, edges, matching, depth); };
        const auto batch = run(3);
        check(batch.size() == std::size(edges) && batch[1].expanded.matches.empty(), "batch skip or size");
        for (std::size_t i = 0; i < batch.size(); ++i)
            same(matchGuidedHct(images[edges[i][0]], images[edges[i][1]], matching), batch[i]);
        check(matchGuidedHctBatch(images, {}, matching).empty(), "empty edge list");
        for (std::size_t bad : {0, 17})
        {
            try { (void)run(bad); throw std::logic_error("accepted invalid depth"); }
            catch (const std::invalid_argument&) {}
        }
        const std::array<std::size_t, 2> invalid[]{{0, 1}, {0, 3}};
        try { (void)matchGuidedHctBatch(images, invalid, matching); throw std::logic_error("bad pair"); }
        catch (const std::out_of_range&) {}
        if (matching.execution.execution != Execution::Cpu)
        {
            check(images[0].detailDeviceBuildCount() == 1 && images[1].detailDeviceBuildCount() == 1 &&
                  images[2].detailDeviceBuildCount() == 0, "repeated pair upload or empty preload");
            images[1].clearDeviceCache();
            const auto reloaded = run(1);
            for (std::size_t i = 0; i < batch.size(); ++i) same(batch[i], reloaded[i]);
            check(images[1].detailDeviceBuildCount() == 2 && images[1].seeds.deviceUploadCount() == 2,
                  "explicit cache release");
            // Changing values without resizing either input must invalidate the snapshot.
            auto& detail = images[1].detail;
            for (auto& row : detail.descriptors) row.fill(0);
            const auto edited = matchGuidedHct(images[0], images[1], matching);
            check(images[1].detailDeviceBuildCount() == 3 &&
                  edited.expanded.matches.size() != batch.front().expanded.matches.size(), "stale descriptor cache");
            detail.keypoints[0].polarity *= -1;
            detail.keypoints[0].x = 0;
            const auto moved = matchGuidedHct(images[0], images[1], matching);
            check(images[1].detailDeviceBuildCount() == 4, "stale spatial grid");
            images[1].clearDeviceCache();
            same(moved, matchGuidedHct(images[0], images[1], matching));
        }
        std::stop_source stop;
        stop.request_stop();
        matching.execution.cancellation = stop.get_token();
        try { (void)run(2); throw std::logic_error("ignored batch cancellation"); }
        catch (const std::runtime_error&) {}
    }

    void checkTensor(bool requireGpu)
    {
        using namespace plamatch;
        const auto image = texture();
        auto shifted = image;
        for (std::size_t y = 2; y < image.height; ++y)
            for (std::size_t x = 3; x < image.width; ++x)
                shifted.at(x, y) = image.at(x - 3, y - 2);
        GuidedHctOptions extraction;
        extraction.execution = requireGpu ? Execution::PlaMatrixGpu : Execution::PlaMatrixAuto;
        extraction.seedLimit = 320;
        extraction.detailLimit = 1024;
        GuidedHctBuilder builder;
        auto a = builder.extract(image, extraction);
        if (requireGpu)
            check(a.detailDeviceBuildCount() == 1 && a.seeds.deviceUploadCount() == 1, "missing CUDA preload");
        extraction.preloadDeviceDetail = false;
        auto b = builder.extract(shifted, extraction);
        check(b.detailDeviceBuildCount() == 0 && b.seeds.deviceUploadCount() == 0, "deferred preparation");
        if (a.detail.execution.starts_with("plamatrix:cpu:")) checkUnavailable();
        const auto backend = requireGpu ? "plamatrix:cuda:" : "plamatrix:";
        for (const auto* level : {&a, &b})
        {
            const auto& seeds = level->seeds.features();
            seeds.validate();
            level->detail.validate();
            check(seeds.execution.starts_with(backend) && level->detail.execution.starts_with(backend),
                  "guided extraction backend");
            std::cout << "tensor features " << seeds.keypoints.size() << " " << level->detail.keypoints.size() << '\n';
            check(seeds.keypoints.size() == extraction.seedLimit &&
                  level->detail.keypoints.size() == extraction.detailLimit, "guided tensor quotas");
            for (std::size_t i = 0; i < level->detail.keypoints.size(); ++i)
                check(level->detail.keypoints[i].sourceId == i, "detail orientation collapsed");
        }
        // Use the same descriptors on both paths. The seed groups fit the CPU
        // exact-search budget. Isolate the grid lookup from float XY tie breaks.
        MatchOptions matching;
        matching.localConsistency = false;
        const auto reference = matchGuidedHct(a, b, matching);
        matching.execution.execution = extraction.execution;
        const auto actual = matchGuidedHct(a, b, matching);
        check(actual.seeds.execution.starts_with(backend) && actual.expanded.execution.starts_with(backend),
              "guided matching backend");
        check(actual.seeds.matches.size() == reference.seeds.matches.size(), "seed parity");
        if (requireGpu)
        {
            auto reloaded = builder.extract(image, extraction);
            const auto lazy = matchGuidedHct(reloaded, b, matching);
            same(actual, lazy);
            check(reloaded.seeds.deviceUploadCount() == 1 && reloaded.detailDeviceBuildCount() == 1,
                  "delayed CUDA cache build");
        }
        check(actual.expanded.directionalCount == reference.expanded.directionalCount, "directional parity");
        check(actual.expanded.matches.size() > 500 &&
              actual.expanded.matches.size() == reference.expanded.matches.size(), "guided count parity");
        for (std::size_t i = 0; i < reference.expanded.matches.size(); ++i)
        {
            const auto& p = reference.expanded.matches[i];
            const auto& q = actual.expanded.matches[i];
            check(p.first == q.first && p.second == q.second && q.firstDescriptor == q.first &&
                  q.secondDescriptor == q.second && p.distance == q.distance && p.ratio == q.ratio,
                  "guided order, orientation or quality changed");
        }
        matching.localConsistency = true;
        const auto filtered = matchGuidedHct(a, b, matching);
        check(filtered.expanded.matches.size() > 500 && filtered.expanded.beforeLocalFilter > 0, "guided filter");
        std::size_t correct = 0;
        for (const auto& m : filtered.expanded.matches)
        {
            const auto& p = a.detail.keypoints[m.first];
            const auto& q = b.detail.keypoints[m.second];
            correct += std::hypot(q.x - p.x - 3, q.y - p.y - 2) <= 2;
        }
        check(correct * 100 >= 98 * filtered.expanded.matches.size(), "guided translation accuracy");
        const auto replay = [&]
        {
            auto again = matchGuidedHct(a, b, matching);
            check(again.expanded.matches.size() == filtered.expanded.matches.size(), "tensor repeat count");
            for (std::size_t i = 0; i < again.expanded.matches.size(); ++i)
            {
                const auto& x = again.expanded.matches[i];
                const auto& y = filtered.expanded.matches[i];
                check(x.first == y.first && x.second == y.second && x.ratio == y.ratio, "tensor repeat order");
            }
        };
        if (requireGpu)
        {
            auto background = std::async(std::launch::async, replay);
            replay();
            background.get();
        }
        check(a.seeds.deviceUploadCount() == 1 && b.seeds.deviceUploadCount() == 1, "seed tensor cache");
        extraction.detailLimit = 2400;
        const auto sparse = builder.extract(image, extraction);
        auto cpu = extraction;
        cpu.execution = Execution::Cpu;
        const auto sparseCpu = builder.extract(image, cpu);
        const auto n = sparse.detail.keypoints.size(), m = sparseCpu.detail.keypoints.size();
        std::cout << "uncapped detail CPU=" << m << " tensor=" << n << '\n';
        check(n > 1024 && n < extraction.detailLimit && n * 100 >= m * 98 && m * 100 >= n * 98,
              "sparse detail quota");
        auto flat = image;
        std::fill(flat.gray.begin(), flat.gray.end(), 0.5f);
        auto empty = builder.extract(flat, extraction);
        check(matchGuidedHct(a, empty, matching).expanded.matches.empty(), "empty guided extraction");
        checkBatch(std::move(a), std::move(b), std::move(empty), matching);
        std::stop_source stop;
        stop.request_stop();
        extraction.cancellation = stop.get_token();
        matching.execution.cancellation = stop.get_token();
        try { (void)builder.extract(image, extraction); throw std::logic_error("tensor extraction cancellation"); }
        catch (const std::runtime_error&) {}
        try { (void)matchGuidedHct(sparse, sparse, matching); throw std::logic_error("tensor matching cancellation"); }
        catch (const std::runtime_error&) {}
        std::cout << filtered.expanded.execution << " matches=" << filtered.expanded.matches.size()
                  << " within_2px=" << correct << '\n';
    }
}

int main(int argc, char** argv)
try
{
    if (argc > 1)
    {
        if (std::string_view(argv[1]) == "--no-tensor") checkUnavailable();
        else checkTensor(std::string_view(argv[1]) == "--require-gpu");
        return 0;
    }
    const auto image = texture();
    plamatch::GuidedHctOptions options;
    options.seedLimit = 320;
    options.detailLimit = 640;
    plamatch::GuidedHctBuilder builder;
    auto a = builder.extract(image, options);
    auto b = builder.extract(image, options);
    const auto& seeds = a.seeds.features();
    seeds.validate();
    a.detail.validate();
    std::cout << "features " << seeds.keypoints.size() << " " << a.detail.keypoints.size() << '\n';
    check(seeds.keypoints.size() == options.seedLimit, "seed quota");
    check(a.detail.keypoints.size() > seeds.keypoints.size() &&
          a.detail.keypoints.size() <= options.detailLimit, "detail quota");
    for (std::size_t i = 0; i < a.detail.keypoints.size(); ++i)
        check(a.detail.keypoints[i].sourceId == i, "distinct detail orientations");

    auto matches = plamatch::matchGuidedHct(a, b);
    std::cout << "matches " << matches.seeds.matches.size() << " " << matches.expanded.matches.size() << '\n';
    const auto canonical = std::count_if(seeds.keypoints.begin(), seeds.keypoints.end(), [&](const auto& p)
        { return &p == &seeds.keypoints[p.sourceId]; });
    check(matches.seeds.matches.size() >= static_cast<std::size_t>(canonical) * 9 / 10, "self seeds");
    check(matches.expanded.matches.size() > 330, "self guided matches");
    for (const auto& m : matches.expanded.matches)
        check(m.first == m.second && m.firstDescriptor == m.first &&
              m.secondDescriptor == m.second && m.distance == 0, "guided descriptor identity");
    check(matches.expanded.beforeLocalFilter >= matches.expanded.matches.size(), "filter count");

    const auto verify = [&]
    {
        const auto again = plamatch::matchGuidedHct(a, b);
        const auto& current = again.expanded.matches;
        check(current.size() == matches.expanded.matches.size(), "concurrent match count");
        for (std::size_t i = 0; i < current.size(); ++i)
        {
            const auto& previous = matches.expanded.matches[i];
            check(current[i].first == previous.first && current[i].second == previous.second &&
                  current[i].ratio == previous.ratio, "concurrent order");
        }
    };
    auto task = std::async(std::launch::async, verify);
    verify();
    task.get();
    // A strict nearest-two ratio alone is not enough for guided expansion
    // when a polarity grid holds too few candidates for a reliable search.
    auto sparse = options;
    sparse.detailLimit = 160;
    auto reduced = builder.extract(image, sparse);
    const auto few = plamatch::matchGuidedHct(reduced, reduced);
    check(few.seeds.matches.size() >= 10 && few.expanded.matches.empty(), "sparse detail gate");
    auto wrongSize = builder.extract(image, options);
    ++wrongSize.detail.width;
    try
    {
        (void)plamatch::matchGuidedHct(a, wrongSize);
        throw std::logic_error("accepted incompatible seed and detail geometries");
    }
    catch (const std::invalid_argument&) {}
    auto invalid = options;
    invalid.detailLimit = 0;
    try
    {
        (void)builder.extract(image, invalid);
        throw std::logic_error("accepted invalid detail limit");
    }
    catch (const std::invalid_argument&) {}

    auto flat = image;
    std::fill(flat.gray.begin(), flat.gray.end(), 0.5F);
    auto empty = builder.extract(flat, options);
    check(plamatch::matchGuidedHct(a, empty).expanded.matches.empty(), "flat input");
    checkBatch(std::move(a), std::move(b), std::move(empty), {});
    std::stop_source stop;
    stop.request_stop();
    plamatch::MatchOptions cancelled;
    cancelled.execution.cancellation = stop.get_token();
    options.cancellation = stop.get_token();
    try
    {
        (void)builder.extract(image, options);
        throw std::logic_error("ignored extraction cancellation");
    }
    catch (const std::runtime_error&) {}
    try
    {
        (void)plamatch::matchGuidedHct(reduced, reduced, cancelled);
        throw std::logic_error("ignored cancellation");
    }
    catch (const std::runtime_error&) {}
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
