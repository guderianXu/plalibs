#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string_view>

#include "../src/hct/internal.h"

namespace
{
    using namespace plamatch;
    using namespace plamatch::hct_detail;

    void require(bool condition, const char* message)
    {
        if (!condition) throw std::runtime_error(message);
    }

    template<class F>
    void requireCancelled(F run)
    {
        try
        {
            run();
        }
        catch (const std::runtime_error& ex)
        {
            require(std::string_view(ex.what()) == "PlaMatch operation cancelled", "unexpected cancellation error");
            return;
        }
        throw std::runtime_error("cancelled batch continued");
    }

    void checkScalarSamples()
    {
        // Independent bytes from the serial implementation, including clamped
        // samples at the left and top edges and two different gradient steps.
        GrayImage image{73, 63, std::vector<float>(73 * 63)};
        for (int y = 0; y < 63; ++y)
            for (int x = 0; x < 73; ++x)
                image.at(x, y) = float((37 * x + 17 * y + x * y % 131) % 256) / 256.f;
        constexpr BinaryDescriptor unrotated{
            129, 125, 48, 192, 253, 60, 2, 255, 252, 195, 176, 111, 195, 123, 9, 72,
            240, 120, 254, 159, 127, 0, 6, 112, 128, 99, 206, 255, 127, 142, 115, 55,
            248, 255, 254, 63, 2, 39, 112, 129, 3, 76, 92, 28, 238, 115, 55, 248,
            231, 255, 249, 61, 6, 0, 0, 120, 12, 0, 0, 12, 243, 63, 0, 0};
        constexpr BinaryDescriptor rotated{
            3, 250, 241, 192, 47, 132, 185, 19, 126, 131, 110, 204, 30, 155, 109, 11,
            112, 136, 0, 126, 127, 0, 224, 254, 247, 15, 0, 0, 231, 255, 159, 72,
            167, 243, 9, 252, 191, 255, 249, 192, 63, 31, 126, 62, 223, 255, 31, 222,
            223, 247, 119, 0, 32, 233, 255, 39, 93, 250, 58, 84, 239, 126, 2, 0};
        require(computeMldb(image, 0.25f, 36.f, 2.f, 0.f) == unrotated, "MLDB left boundary changed");
        require(computeMldb(image, 37.25f, 3.125f, 2.5f, 0.625f) == rotated, "rotated MLDB bytes changed");

        for (std::size_t y = 0; y < image.height; ++y)
            for (std::size_t x = 0; x < image.width; ++x)
                image.at(x, y) = float(x) / 128.f;
        const auto horizontal = orientation_peaks(image, 21.f, 21.f, 4.5f);
        require(horizontal.count == 1 && std::abs(horizontal.angles[0]) < 1e-6f, "unexpected ramp direction");
        require(orientation_peaks(image, 20.f, 21.f, 4.5f).count == 0, "incomplete gradient window accepted");
        std::fill(image.gray.begin(), image.gray.end(), 0.5f);
        require(orientation_peaks(image, 35.f, 31.f, 1.6f).count == 0, "flat histogram produced a direction");
    }

    void checkBatches()
    {
        std::mt19937 rng(923);
        std::array<Octave, 2> pyramid;
        for (int octave = 0; octave < 2; ++octave)
        {
            for (int level = 1; level <= 3; ++level)
            {
                auto& image = pyramid[octave].gaussian[level];
                image = {std::size_t(211 >> octave), std::size_t(191 >> octave)};
                for (auto& sample : image.pixels()) sample = float(rng() % 4096) / 4096;
            }
        }
        std::vector<Candidate> candidates(1031);
        for (std::size_t i = 0; i < candidates.size(); ++i)
        {
            // Include empty histograms, both polarities, and highly uneven window sizes.
            candidates[i] = {i % 23 == 0 ? 1.f : float(23 + rng() % 55) + 0.25f,
                             float(23 + rng() % 46) + 0.75f, i < 512 ? 1.6f : 4.5f, float(i % 17) / 17,
                             int(i % 2), 1 + int(i % 3), i % 5 ? 1 : -1};
        }

        for (std::size_t n : {0, 1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 513, 1031})
        {
            const auto input = std::span(candidates).first(n);
            const auto rows = assignOrientations(pyramid, input, 0.5f, {});
            std::size_t next = 0;
            for (std::size_t i = 0; i < n; ++i)
            {
                const auto& p = candidates[i];
                const auto& level = pyramid[p.octave].gaussian[p.level];
                const float factor = std::ldexp(0.5f, p.octave);
                for (const float angle : orientation_peaks(level, p.x, p.y, p.scale))
                {
                    require(next < rows.size(), "lost orientation");
                    const auto& row = rows[next++];
                    require(row.detector_id == i && row.orientation == angle && row.octave == p.octave &&
                                row.level == p.level && row.laplacian_sign == p.laplacian_sign &&
                                row.response == p.response && row.scale == p.scale * factor &&
                                row.x == (p.x - 0.5f) * factor + 0.5f && row.y == (p.y - 0.5f) * factor + 0.5f,
                            "parallel orientation differs from candidate and bin order");
                }
            }
            require(next == rows.size(), "spurious orientation");
        }

        // Five variants per detector force groups to straddle different worker boundaries.
        // Leave holes in the detector ids as the second spatial selection does.
        std::vector<Row> selected;
        for (std::size_t i = 1; i < 420; i += 3)
        {
            const auto& p = candidates[i];
            for (int j = -2; j <= 2; ++j)
                selected.push_back({p.x, p.y, p.scale, p.response, j * 0.71f, p.octave, p.level, p.laplacian_sign, i});
        }
        std::stable_partition(selected.begin(), selected.end(), [](const Row& row) { return row.laplacian_sign < 0; });
        std::map<std::size_t, std::size_t> first;
        HctFeatures expected{211, 191, {}, {}};
        for (const auto& row : selected)
        {
            const auto id = row.detector_id;
            const auto canonical = first.emplace(id, expected.keypoints.size()).first->second;
            expected.keypoints.push_back({row.x - 0.5, row.y - 0.5, row.scale, row.orientation, row.response, id,
                                          canonical, row.laplacian_sign});
            const auto& p = candidates[id];
            expected.descriptors.push_back(make_mldb_descriptor(pyramid[p.octave].gaussian[p.level],
                                                               p.x, p.y, p.scale, -row.orientation));
        }
        const auto check = [&]
        {
            for (std::size_t n : {0, 1, 31, 32, 33, 63, 64, 65, 129, 257, 699, 700})
            {
                HctFeatures actual{211, 191, {}, {}};
                describeRows(pyramid, candidates, std::span(selected).first(n), actual, {});
                actual.validate();
                require(actual.keypoints.size() == n, "wrong descriptor row count");
                for (std::size_t i = 0; i < n; ++i)
                {
                    const auto& a = actual.keypoints[i];
                    const auto& b = expected.keypoints[i];
                    require(a.detectorId == b.detectorId && a.sourceId == b.sourceId && a.polarity == b.polarity &&
                                a.x == b.x && a.y == b.y && a.scale == b.scale && a.orientation == b.orientation &&
                                a.response == b.response && actual.descriptors[i] == expected.descriptors[i],
                            "parallel descriptor, geometry or canonical row changed");
                }
            }
        };
        auto other = std::async(std::launch::async, check);
        check();
        other.get();

        std::stop_source stop;
        stop.request_stop();
        const ExecutionOptions cancelled{Execution::Cpu, stop.get_token()};
        requireCancelled([&] { assignOrientations(pyramid, candidates, 1.f, cancelled); });
        requireCancelled([&] { describeRows(pyramid, candidates, selected, expected, cancelled); });
    }
}

int main()
{
    try
    {
        checkScalarSamples();
        checkBatches();
        std::cout << "HCT batch order, canonical rows, descriptor bytes, concurrency and cancellation passed\n";
        return 0;
    }
    catch (const std::exception& ex)
    {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
