#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>

#include "../src/hct/index.h"
#include "../src/hct/guided_internal.h"
#include "../src/image_ops.h"

namespace
{
    using namespace plamatch;
    using namespace plamatch::hct_detail;

    void require(bool condition, const char* message)
    {
        if (!condition) throw std::runtime_error(message);
    }

    // Deliberately use permuted input rows, repeated centres, many equal distances,
    // searches that end mid-forest and searches which exhaust the whole index.
    std::uint64_t nearestSignature(std::size_t n, int kind, BatchRandom* batch)
    {
        std::mt19937 rng(427 + static_cast<unsigned>(n));
        std::vector<BinaryDescriptor> data(n + 17);
        for (std::size_t i = 0; i < data.size(); ++i)
        {
            auto& d = data[i];
            if (kind == 1)
            {
                d.fill(0);
                for (int k = 0; k < 12; ++k)
                {
                    const auto bit = rng() % 8;
                    d[rng() % 62] |= std::uint8_t(1U << bit);
                }
            }
            else if (kind == 2)
                d.fill(static_cast<std::uint8_t>(i % 3));
            else
                for (auto& x : d) x = static_cast<std::uint8_t>(rng());
            if (i && i % 9 == 0) d = data[i - 1];
        }
        std::vector<std::size_t> target(n);
        std::iota(target.begin(), target.end(), std::size_t{0});
        for (std::size_t i = n; i > 1; --i) std::swap(target[i - 1], target[rng() % i]);
        std::vector<std::size_t> queries(197);
        for (auto& row : queries) row = rng() % data.size();
        Tree tree(data, target, 0xcab123U, batch);
        const auto result = tree.search(data, queries, {});
        require(result.size() == queries.size(), "missing query rows");
        std::uint64_t hash = 14695981039346656037ULL;
        for (const auto& pair : result)
        {
            for (const auto v : {std::uint32_t(pair.first), std::uint32_t(pair.second),
                                 pair.firstDistance, pair.secondDistance})
                hash = (hash ^ v) * 1099511628211ULL;
        }
        return hash;
    }

    void checkForest()
    {
        struct Case
        {
            std::size_t rows;
            int kind;
            std::uint64_t ordinary;
            std::uint64_t ordered;
        };
        // Frozen from the previous CPU search. Include both nearest ids (even on
        // ties), both distances and the shared Guided batch RNG across builds.
        constexpr Case cases[]{
            {0, 0, 2632871814217961761ULL, 2632871814217961761ULL},
            {1, 0, 15817153594385039896ULL, 15817153594385039896ULL},
            {199, 0, 7506973105689252872ULL, 7506973105689252872ULL},
            {200, 0, 14540937431577036667ULL, 15508339774539697017ULL},
            {201, 0, 4127178099633110460ULL, 11242148759270789058ULL},
            {999, 0, 6330493909009969835ULL, 5332126557856006265ULL},
            {1000, 0, 17735195304336968750ULL, 10142070893213304959ULL},
            {1001, 0, 7860655840342474153ULL, 9580676436635858643ULL},
            {1171, 1, 15903076766840085952ULL, 495903027822631720ULL},
            {2107, 2, 5514038057471229907ULL, 5514038057471229907ULL},
            {4097, 0, 1301254762528855013ULL, 8811167241657682103ULL},
            {4097, 1, 10105759530088061985ULL, 4584145660634221059ULL},
        };
        BatchRandom batch;
        for (const auto& c : cases)
        {
            require(nearestSignature(c.rows, c.kind, nullptr) == c.ordinary, "HCT nearest two changed");
            require(nearestSignature(c.rows, c.kind, &batch) == c.ordered, "Guided HCT traversal or RNG changed");
        }

        std::vector<BinaryDescriptor> descriptors(1024);
        std::mt19937 rng(431);
        for (auto& descriptor : descriptors)
            for (auto& byte : descriptor) byte = static_cast<std::uint8_t>(rng());
        std::vector<std::size_t> rows(descriptors.size());
        std::iota(rows.begin(), rows.end(), std::size_t{0});
        // Even at the maximum 32 workers, every worker passes stamp 255.
        const Tree built(descriptors, rows, 31);
        std::vector<std::size_t> many(32 * 260);
        for (std::size_t i = 0; i < many.size(); ++i) many[i] = rows[i % 31];
        const auto shortRun = built.search(descriptors, std::span(many).first(31), {});
        const auto longRun = built.search(descriptors, many, {});
        for (std::size_t i = 0; i < longRun.size(); ++i)
        {
            const auto& a = shortRun[i % 31];
            const auto& b = longRun[i];
            require(a.first == b.first && a.second == b.second && a.firstDistance == b.firstDistance &&
                        a.secondDistance == b.secondDistance, "stale visit stamp");
        }

        std::stop_source stop;
        stop.request_stop();
        const ExecutionOptions cancelled{Execution::Cpu, stop.get_token()};
        try
        {
            Tree tree(descriptors, rows, 31, nullptr, cancelled);
            throw std::logic_error("ignored cancellation while building a forest");
        }
        catch (const std::runtime_error& e)
        {
            require(std::string_view(e.what()) == "PlaMatch operation cancelled", "incorrect cancellation");
        }

        try
        {
            (void)built.search(descriptors, rows, cancelled);
            throw std::logic_error("cancelled search continued");
        }
        catch (const std::runtime_error& e)
        {
            require(std::string_view(e.what()) == "PlaMatch operation cancelled", "incorrect search cancellation");
        }
    }

    void checkGaussian()
    {
        std::mt19937 rng(403);
        std::vector<float> scratch;
        for (const auto [w, h] : {std::pair<int, int>{1, 14}, {73, 1}, {5, 3}, {16, 19}, {17, 17}, {31, 65}, {32, 47},
                                  {33, 32}, {63, 32}, {64, 42}, {65, 71}, {127, 65}, {128, 135}, {129, 256},
                                  {509, 383}, {1024, 257}, {1537, 129}})
        {
            GrayImage image{std::size_t(w), std::size_t(h), std::vector<float>(w * h)};
            for (auto& v : image.gray) v = (int(rng() % 65537) - 32768) / 32768.f;
            for (const auto sigma : {0.05, 0.25, 0.87, 1.226, 1.52, 1.95, 2.453, 2.75, 4.1, 100.0})
            {
                if (sigma == 100.0 && w * h > 4096) continue;
                auto ref = detail::gaussianBlur(image, sigma);
                auto result = detail::gaussianBlur(image, sigma, {}, &scratch);
                require(result.width == image.width && result.height == image.height, "blur shape changed");
                require(std::memcmp(ref.gray.data(), result.gray.data(), ref.gray.size() * sizeof(float)) == 0,
                        "Gaussian tap order, clamping or vector tail changed");
                // Exercise the uninitialised-output path with poisoned storage and two guard values.
                std::vector<float> output(image.gray.size() + 2, std::numeric_limits<float>::quiet_NaN());
                output.front() = 3.f;
                output.back() = -3.f;
                detail::gaussianBlurRows(image, detail::gaussianKernel(sigma), {}, scratch,
                                         std::span(output).subspan(1, image.gray.size()));
                require(output.front() == 3.f && output.back() == -3.f &&
                            std::memcmp(output.data() + 1, ref.gray.data(), ref.gray.size() * sizeof(float)) == 0,
                        "incomplete or out-of-bounds Gaussian layer");
            }
        }
    }
}

int main()
{
    try
    {
        checkForest();
        checkGaussian();
        std::cout << "CPU Gaussian and both eight-tree traversals passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
