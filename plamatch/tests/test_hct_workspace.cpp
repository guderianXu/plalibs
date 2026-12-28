#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

#include "../benchmarks/scale_fixture.h"
#include "../src/hct/internal.h"
#include "../src/pyramid_workspace.h"
#include "../src/parallel_rows.h"
#include "plamatch/guided_hct.h"

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace
{
    using namespace plamatch;
    using namespace plamatch::hct_detail;
    using namespace std::chrono_literals;
    constexpr std::size_t MiB = 1024 * 1024;

    void require(bool ok, const char* reason)
    {
        if (!ok) throw std::logic_error(reason);
    }

    auto acquirePyramidWorkspace(std::size_t elements)
    {
        return detail::acquirePyramidWorkspace(detail::PyramidKind::Hct, elements);
    }

    void cacheLifetime()
    {
        const auto original = setHctWorkspaceCacheLimit(6 * MiB);
        clearHctWorkspaceCache();
        auto a = acquirePyramidWorkspace(MiB);
        require(reinterpret_cast<std::uintptr_t>(a->pixels.get()) % 64 == 0, "unaligned arena");
        a->pixels[7] = 13.f;
        std::shared_ptr<float[]> alias(a, a->pixels.get());
        a.reset();
        require(clearHctWorkspaceCache() == 0, "reclaimed a live level");
        auto b = acquirePyramidWorkspace(MiB);
        require(b->pixels.get() != alias.get(), "two images shared writable memory");
        b->pixels[7] = 5.f;
        require(alias[7] == 13.f, "live level overwritten");
        alias.reset();
        // A compatible buffer can be larger than the request. Do not rely on
        // retention when the OS reports memory pressure.
        auto c = acquirePyramidWorkspace(MiB - 1);
        require(c->capacity >= MiB - 1 && c->pixels.get() != b->pixels.get(), "invalid cache hit");
        if (c->capacity == MiB) require(c->pixels[7] == 13.f, "cache returned the wrong workspace");
        c->scratch.resize(1024);
        c.reset();
        b.reset();
        require(clearHctWorkspaceCache() <= 6 * MiB, "idle byte limit exceeded");
        require(clearHctWorkspaceCache() == 0, "cache clear did not release all idle storage");
        auto large = acquirePyramidWorkspace(2 * MiB);
        large.reset();
        require(clearHctWorkspaceCache() == 0, "oversize workspace retained");
        auto ring = acquirePyramidWorkspace(MiB);
        ring->scratch.resize(MiB);
        ring.reset();
        require(clearHctWorkspaceCache() == 0, "workspace budget excluded scratch capacity");
        auto wide = acquirePyramidWorkspace(MiB);
        wide.reset();
        auto narrow = acquirePyramidWorkspace(MiB / 2);
        require(narrow->capacity == MiB / 2, "oversized allocation reused for a small request");
        narrow.reset();
        clearHctWorkspaceCache();
        auto held = acquirePyramidWorkspace(MiB);
        require(setHctWorkspaceCacheLimit(0) == 6 * MiB, "unexpected old limit");
        held.reset();
        require(clearHctWorkspaceCache() == 0, "disabled cache accepted a returned buffer");
        require(setHctWorkspaceCacheLimit(original) == 0, "cache limit did not remain disabled");
    }

    void variableSizeReuse()
    {
        const auto previous = setHctWorkspaceCacheLimit(128 * MiB);
        clearHctWorkspaceCache();
        // Sizes passed to acquirePyramidWorkspace are counts of floats.
        const auto small = 16 * MiB / sizeof(float);
        const auto large = 48 * MiB / sizeof(float);
        auto narrow = acquirePyramidWorkspace(small);
        narrow.reset();
        auto wide = acquirePyramidWorkspace(large);
        require(wide->capacity >= large, "undersized workspace after growth");
        require(clearHctWorkspaceCache() == 0, "obsolete large slot kept on growth");
        wide->pixels[7] = 37.f;
        wide.reset();
        auto next = acquirePyramidWorkspace(small);
        // Under OS memory pressure both retention and borrowing can be skipped.
        require(clearHctWorkspaceCache() == 0, "large slot unused after downsizing");
        if (next->capacity == large) require(next->pixels[7] == 37.f, "incorrect large-slot reuse");
        next.reset();
        clearHctWorkspaceCache();

        auto a = acquirePyramidWorkspace(small);
        auto b = acquirePyramidWorkspace(large);
        auto c = acquirePyramidWorkspace(MiB);
        a.reset();
        b.reset();
        c.reset();
        auto replacement = acquirePyramidWorkspace(large + MiB);
        const auto kept = clearHctWorkspaceCache();
        require(kept == 0 || kept == 4 * MiB || kept == 16 * MiB || kept == 20 * MiB,
                "growing a slot disturbed unrelated sizes");
        replacement.reset();
        require(clearHctWorkspaceCache() <= 128 * MiB, "oversize retention after growth");
        setHctWorkspaceCacheLimit(previous);
    }

    void checkFeatures(const HctFeatures& a, const HctFeatures& b)
    {
        const auto fields = [](const Keypoint& p)
        {
            return std::tie(p.x, p.y, p.scale, p.orientation, p.response, p.detectorId, p.sourceId, p.polarity);
        };
        require(a.width == b.width && a.height == b.height && a.execution == b.execution &&
                a.keypoints.size() == b.keypoints.size() && a.descriptors == b.descriptors, "features differ");
        for (std::size_t i = 0; i < a.keypoints.size(); ++i)
            require(fields(a.keypoints[i]) == fields(b.keypoints[i]), "keypoint order or values changed");
    }

    void mixedExtractions()
    {
        const std::array<int, 4> scales{1, 0, 2, 1};
        std::array<GrayImage, 4> images;
        for (int i = 0; i < 4; ++i) images[i] = scale_fixture::scene(503 + i * 12);
        auto mask = images[0];
        std::fill_n(mask.gray.begin(), mask.gray.size() / 3, 0.f);
        const auto extract = [&](int i)
        {
            HctOptions options;
            options.maxKeypoints = 1024;
            options.downscale = scales[i];
            return extractHct(images[i], options, i == 0 ? &mask : nullptr);
        };
        const auto original = setHctWorkspaceCacheLimit(0);
        std::array<HctFeatures, 4> expected;
        for (int i = 0; i < 4; ++i) expected[i] = extract(i);
        const auto reference = GuidedHctBuilder().extract(images[2]);
        setHctWorkspaceCacheLimit(48 * MiB);
        std::vector<std::future<void>> tasks;
        for (int w = 0; w < 8; ++w)
            tasks.push_back(std::async(std::launch::async, [&, w]
            {
                for (int j = 0; j < 3; ++j)
                {
                    const auto i = (w + j) % 4;
                    if (w == 1) clearHctWorkspaceCache();
                    if (w == 3) setHctWorkspaceCacheLimit(j == 1 ? 0 : 48 * MiB);
                    if (w == 2 && j == 0)
                    {
                        const auto got = GuidedHctBuilder().extract(images[2]);
                        checkFeatures(reference.seeds.features(), got.seeds.features());
                        checkFeatures(reference.detail, got.detail);
                    }
                    else checkFeatures(expected[i], extract(i));
                }
            }));
        for (auto& task : tasks) task.get();
        require(clearHctWorkspaceCache() <= 48 * MiB, "concurrent returns exceeded the cache limit");
        setHctWorkspaceCacheLimit(original);
    }

    void checkTeam(detail::CpuTeam team)
    {
        const auto count = std::min<std::size_t>(8, team.limit);
        std::array<std::atomic<int>, 53> visits{};
        const auto visit = [&](std::size_t, std::size_t first, std::size_t last)
        {
            for (auto i = first; i < last; ++i) ++visits[i];
        };
        bool caught = false;
        try
        {
            detail::parallelCpuRows(team, visits.size(), count, [&](std::size_t w, std::size_t, std::size_t)
            {
                if (w + 1 == count) throw std::runtime_error("stripe failure");
            });
        }
        catch (const std::runtime_error& e) { caught = std::string(e.what()) == "stripe failure"; }
        require(caught, "lost a row worker exception");
        detail::parallelCpuRows(team, visits.size(), count, visit);
        for (auto& n : visits) require(n.load() == 1, "missing or duplicated row after exception");
    }

    void admissionAndCancellation()
    {
        detail::CpuExtractionJob a(8192, 8192, 1, {});
        checkTeam(a.team());
        const auto domains = a.team().domains;
        if (!domains.preferred) return;
        std::future<bool> blocked;
        {
            detail::CpuExtractionJob b(4097, 4097, 0, {});
            const auto left = a.team(), right = b.team();
            require(left.mask == domains.preferred && right.mask == domains.other && !(left.mask & right.mask),
                    "overlapping or incorrect CCD assignment");
            require(left.limit == std::size_t(std::popcount(left.mask)) &&
                    right.limit == std::size_t(std::popcount(right.mask)), "unexpected CPU share");
            checkTeam(left);
            checkTeam(right);
            std::stop_source cancel;
            std::promise<void> entered;
            auto started = entered.get_future();
            blocked = std::async(std::launch::async, [token = cancel.get_token(), &entered]
            {
                entered.set_value();
                try { detail::CpuExtractionJob queued(8192, 8192, 1, token); }
                catch (const std::runtime_error& e) { return std::string(e.what()) == "PlaMatch operation cancelled"; }
                return false;
            });
            started.get();
            require(blocked.wait_for(25ms) == std::future_status::timeout, "admitted a third large pyramid");
            cancel.request_stop();
            require(blocked.wait_for(5s) == std::future_status::ready && blocked.get(), "queued cancellation stalled");
        }
        require(!a.team().mask, "last image failed to recover both CCDs");
        if (domains.smallBytes == 32 * MiB)
        {
            // The existing full-size job owns half of the budget. On the other
            // CCD, one 768-square and two 512-square pyramids fit together.
            std::stop_source deadline;
            auto mixed = std::async(std::launch::async, [&, token = deadline.get_token()]
            {
                if (!detail::availableCacheDomains().preferred) return;
                detail::CpuExtractionJob medium(3072, 3072, 4, token);
                detail::CpuExtractionJob small(4096, 4096, 8, token);
                detail::CpuExtractionJob other(512, 512, 1, token);
                require(a.team().mask == domains.preferred, "large job migrated during mixed extraction");
                for (const auto team : {medium.team(), small.team(), other.team()})
                {
                    const auto share = std::max<std::size_t>(1, std::popcount(domains.other) / 3);
                    require(team.mask == domains.other && team.limit == share, "incorrect mixed-size CPU share");
                }
            });
            if (mixed.wait_for(5s) != std::future_status::ready) deadline.request_stop();
            mixed.get();
        }
        detail::CpuExtractionJob next(8192, 8192, 1, {});
        require(next.team().mask == domains.other, "cancelled job leaked capacity");
    }

#ifdef _WIN32
    void restrictedCaller()
    {
        const auto d = detail::availableCacheDomains();
        if (!d.preferred) return;
        const auto mask = d.other & (~d.other + 1);
        const auto old = SetThreadAffinityMask(GetCurrentThread(), mask);
        require(old != 0, "cannot restrict caller");
        const auto available = detail::availableCacheDomains();
        const auto policy = detail::gaussianCachePolicy(8 * MiB);
        const auto restored = SetThreadAffinityMask(GetCurrentThread(), old);
        require(restored == mask && !available.preferred && !policy.workerMask, "ignored caller affinity");
    }
#endif
}

int main()
{
    try
    {
        cacheLifetime();
        variableSizeReuse();
        admissionAndCancellation();
        mixedExtractions();
#ifdef _WIN32
        restrictedCaller();
#endif
        std::cout << "HCT workspace lifetime, CPU scheduling and concurrent output passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
