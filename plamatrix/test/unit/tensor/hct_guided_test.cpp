#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <plamatrix/tensor.h>
#include <plamatrix/tensor/ops/hct_guided.h>

namespace
{
    namespace pm = plamatrix;

    TEST(HctGuided, ScaleQuotaSkipsResponseWinnersAndPreservesOrder)
    {
        float points[7][9]{};
        for (int i = 0; i < 7; ++i)
        {
            points[i][0] = points[i][1] = 10;
            points[i][2] = float(i + 1);
            points[i][4] = float(8 - i);
        }
        points[0][2] = 20;
        points[6][0] = 128;
        const auto host = pm::from_blob(points, {7, 9}, pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32));
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            auto rows = host.to(device);
            const auto out = pm::hct_guided_spatial_indices(rows, 2, 2, 64, 64, 1, true).cpu();
            ASSERT_EQ(out.numel(), 4);
            const std::array<pm::Index, 4> expected{0, 1, 4, 5};
            EXPECT_TRUE(std::equal(expected.begin(), expected.end(), out.data_ptr<pm::Index>()));
            EXPECT_THROW(pm::hct_guided_spatial_indices(rows, 1, 0, 64, 64, 1, true), std::invalid_argument);
            EXPECT_THROW(pm::hct_guided_spatial_indices(rows, 1, std::numeric_limits<pm::Index>::max(),
                                                        64, 64, 1, false), std::overflow_error);
        }
    }

    TEST(HctGuided, UnequalQuotasAndRepeatedScoresAcrossCells)
    {
        constexpr int count = 8191;
        std::vector<std::array<float, 9>> points(count);
        std::mt19937 random(859);
        for (auto& p : points)
            p = {float(random() % 256), float(random() % 192), float(random() % 4 + 1),
                 float(random() % 36), float(random() % 8), 1, 0, random() % 2 ? 1.f : -1.f, 0};
        const auto host = pm::from_blob(points.data(), {count, 9}, pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32));
        for (bool oriented : {false, true})
        {
            const auto select = [oriented](const pm::Tensor& input)
            { return pm::hct_guided_spatial_indices(input, 2345, 641, 256, 192, 1, oriented).cpu(); };
            const auto reference = select(host);
            ASSERT_EQ(reference.numel(), 2986);
            const auto* ids = reference.data_ptr<pm::Index>();
            ASSERT_EQ(std::adjacent_find(ids, ids + reference.numel(), std::greater_equal<pm::Index>{}),
                      ids + reference.numel());
            if (!pm::isAvailable(pm::kCUDA, pm::kFloat32)) continue;
            const auto actual = select(host.to(pm::kCUDA));
            ASSERT_EQ(actual.numel(), reference.numel());
            EXPECT_TRUE(std::equal(ids, ids + reference.numel(), actual.data_ptr<pm::Index>()));
        }
    }

    TEST(HctGuided, PackedThreeSpanLookupMatchesExhaustiveHamming)
    {
        constexpr int n = 173, m = 901;
        std::vector<std::array<std::uint8_t, 64>> query(n), target(m);
        std::vector<std::array<int, 6>> spans(n);
        std::mt19937 random(321);
        for (auto& t : target)
            for (auto& v : t) v = static_cast<std::uint8_t>(random());
        std::vector<int> expected;
        for (int i = 0; i < n; ++i)
        {
            spans[i] = {i % 103, 194, 213, 319 + i, 570, m - i};
            query[i] = target[(i * 53) % m];
            query[i][i % 64] ^= 0x71;
            std::vector<std::pair<int, int>> ranked;
            for (int k = 0; k < 6; k += 2)
                for (int j = spans[i][k]; j < spans[i][k + 1]; ++j)
                {
                    int distance = 0;
                    for (int b = 0; b < 64; ++b)
                        distance += int(std::bitset<8>(query[i][b] ^ target[j][b]).count());
                    ranked.emplace_back(distance, j);
                }
            std::partial_sort(ranked.begin(), ranked.begin() + 2, ranked.end());
            if (ranked[0].first < .8f * ranked[1].first)
                expected.insert(expected.end(), {ranked[0].second, ranked[0].first, ranked[1].first});
            else expected.insert(expected.end(), {-1, 513, 513});
        }
        const auto bytes = pm::TensorOptions().device(pm::kCPU).dtype(pm::kUInt8);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kUInt8)) continue;
            const auto q = pm::from_blob(query.data(), {n, 64}, bytes).to(device);
            const auto t = pm::from_blob(target.data(), {m, 64}, bytes).to(device);
            const auto r = pm::from_blob(spans.data(), {n, 6}, bytes.dtype(pm::kInt32)).to(device);
            const auto actual = pm::hct_guided_search(q, t, r, .8f).cpu();
            ASSERT_EQ(actual.numel(), expected.size());
            EXPECT_TRUE(std::equal(expected.begin(), expected.end(), actual.data_ptr<int>()));
        }
    }

    TEST(HctGuided, BidirectionalWorkspaceMatchesSeparateCallsWithUnequalGrids)
    {
        const auto host = pm::TensorOptions().device(pm::kCPU);
        std::mt19937 random(2267);
        std::vector<std::uint8_t> bytes(275 * 64);
        for (auto& v : bytes) v = static_cast<std::uint8_t>(random());
        int a_start[]{0, 275, 275}, b_start[]{0, 259, 259};
        float xy[][4]{{1, 1, 1, 0}, {4, 4, 1, 0}, {2, 2, 1, 0}};
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            const auto q = pm::from_blob(bytes.data(), {275, 64}, host.dtype(pm::kUInt8)).to(device);
            const auto ids = pm::zeros({275}, host.dtype(pm::kInt32).device(device));
            const auto cells = pm::from_blob(xy, {3, 4}, host.dtype(pm::kFloat32)).to(device);
            const pm::HctGuidedSide a{q, ids, pm::from_blob(a_start, {3}, host.dtype(pm::kInt32)).to(device),
                                      cells, {3, 1, 1, 1, 5, 5, 5}};
            pm::HctGuidedSide b{q.narrow(0, 0, 259), ids.narrow(0, 0, 259),
                                pm::from_blob(b_start, {3}, host.dtype(pm::kInt32)).to(device),
                                cells.narrow(0, 0, 1), {1, 1, 1, 1, 5, 5, 5}};
            const auto result = pm::hct_guided_grid_pair(a, b, .85f).cpu();
            ASSERT_EQ(result.size(0), 534);
            const auto forward = pm::hct_guided_grid_search(q, b.descriptors, ids, b.offsets, cells, a.grid, .85f).cpu();
            const auto reverse = pm::hct_guided_grid_search(b.descriptors, q, b.codes, a.offsets, b.sums, b.grid, .85f).cpu();
            const auto* data = result.data_ptr<int>();
            EXPECT_TRUE(std::equal(data, data + 3 * 275, forward.data_ptr<int>()));
            EXPECT_TRUE(std::equal(data + 3 * 275, data + 3 * 534, reverse.data_ptr<int>()));
            b.codes = ids;
            EXPECT_THROW(pm::hct_guided_grid_pair(a, b, .85f), std::invalid_argument);
        }
    }

    TEST(HctGuided, DeviceGridPredictsBothPolaritiesTiesRadiusAndFallback)
    {
        // Five target columns, each bucket contains 128 descriptors. Each
        // clipped two-column edge still just meets the 256-candidate gate.
        constexpr int rows = 2 * 5 * 128;
        std::vector<std::uint8_t> data(rows * 64, 255);
        for (int j : {0, 512, 640, 1152}) std::fill_n(data.data() + 64 * j, 64, 0);
        int offsets[11]{};
        for (int i = 0; i <= 10; ++i) offsets[i] = i * 128;
        int codes[]{0, 1, 2, 3, 4, 12, 14, 15, 16, -1, 20};
        float cells[9][5]{};
        cells[0][0] = cells[0][1] = 1;
        cells[0][2] = 1;
        cells[2][0] = 90;
        cells[2][1] = 4;
        cells[2][2] = 2;
        cells[1][3] = 3; // equidistant, prefer cell 2 over 0
        pm::HctGuidedGrid grid{9, 1, 5, 1, 10, 50, 10, {50, 0, -375, 0, 1, 0, 0, 0, 1}};
        const auto host = pm::TensorOptions().device(pm::kCPU);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            const auto q = pm::zeros({11, 64}, host.dtype(pm::kUInt8).device(device));
            const auto t = pm::from_blob(data.data(), {rows, 64}, host.dtype(pm::kUInt8)).to(device);
            const auto ids = pm::from_blob(codes, {11}, host.dtype(pm::kInt32)).to(device);
            const auto starts = pm::from_blob(offsets, {11}, host.dtype(pm::kInt32)).to(device);
            const auto sums = pm::from_blob(cells, {9, 5}, host.dtype(pm::kFloat32)).to(device).narrow(1, 0, 4);
            auto run = [&](const pm::HctGuidedGrid& g)
            {
                return pm::hct_guided_grid_search(q, t, ids, starts, sums, g, .8f).cpu();
            };
            const auto result = run(grid);
            const int expected[]{0, 640, 512, 1152, 512, 512, 0, 640, -1, -1, -1};
            for (int i = 0; i < 11; ++i)
                EXPECT_EQ(result.data_ptr<int>()[3 * i], expected[i]) << i;
            auto no_map = grid;
            no_map.homography[8] = 0;
            EXPECT_EQ(run(no_map).data_ptr<int>()[18], -1);
            no_map.source_columns = 4;
            EXPECT_THROW(run(no_map), std::invalid_argument);
            EXPECT_THROW(pm::hct_guided_grid_search(q, t, ids, starts.narrow(0, 0, 10), sums, grid, .8f),
                         std::invalid_argument);
            EXPECT_THROW(pm::hct_guided_grid_search(q, t, ids, starts, sums, grid, 0), std::invalid_argument);
        }
    }

    TEST(HctGuided, ThreeRangesCandidateGateTiesAndInvalidBounds)
    {
        const auto bytes = pm::TensorOptions().device(pm::kCPU).dtype(pm::kUInt8);
        std::vector<std::uint8_t> targets(640 * 64 + 1, 255);
        auto* data = targets.data() + 1;
        for (int row : {0, 122, 309, 475, 503}) std::fill_n(data + 64 * row, 64, 0);
        data[64 * 122] = 15;
        data[64 * 309] = 31;
        data[64 * 475] = 1;
        data[64 * 503] = 1;
        int ranges[][7]{{1, 100, 122, 240, 400, 439, 0},     // exactly 256
                        {1, 100, 122, 240, 400, 438, 0},     // 255
                        {1, 310, 0, 0, 0, 0, 0},             // exact 4/5 threshold
                        {1, 100, 200, 300, 450, 540, 0},     // tied winners
                        {0, 300, 299, 400, 0, 0, 0},         // overlap
                        {-1, 300, 300, 400, 0, 0, 0},
                        {1, 500, 500, 641, 0, 0, 0},
                        {0, 0, 0, 0, 0, 0, 0},
                        {1, 100, 200, 400, 450, 495, 0},
                        {1, 99, 100, 300, 500, 600, 0}};
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kUInt8)) continue;
            const auto q = pm::zeros({10, 64}, bytes.device(device));
            auto t = pm::from_blob(targets.data(), {640 * 64 + 1}, bytes).to(device).narrow(0, 1, 640 * 64)
                         .view({640, 64});
            auto r = pm::from_blob(ranges, {10, 7}, bytes.dtype(pm::kInt32)).to(device).narrow(1, 0, 6);
            const auto out = pm::hct_guided_search(q, t, r, 0.8f).cpu();
            ASSERT_EQ(out.numel(), 30);
            const auto* v = out.data_ptr<int>();
            EXPECT_EQ(v[0], 122);
            EXPECT_EQ(v[1], 4);
            EXPECT_EQ(v[2], 512);
            for (int i = 1; i <= 7; ++i) EXPECT_EQ(v[3 * i], -1) << i;
            EXPECT_EQ(v[24], 475);
            EXPECT_EQ(v[25], 1);
            EXPECT_EQ(v[26], 5);
            EXPECT_EQ(v[27], 503);
            EXPECT_EQ(v[29], 4);
            EXPECT_EQ(pm::hct_guided_search(q, t.narrow(0, 0, 0), r, 0.8f).cpu().data_ptr<int>()[0], -1);
            EXPECT_EQ(pm::hct_guided_search(q.narrow(0, 0, 0), t, r.narrow(0, 0, 0), 0.8f).numel(), 0);
            EXPECT_THROW(pm::hct_guided_search(q, t, r, 1.f), std::invalid_argument);
            EXPECT_THROW(pm::hct_guided_search(q, t, r.narrow(1, 0, 5), 0.8f), std::invalid_argument);
            EXPECT_THROW(pm::hct_guided_search(q, t, r.to(pm::kInt64), 0.8f), std::invalid_argument);
        }
    }
}
