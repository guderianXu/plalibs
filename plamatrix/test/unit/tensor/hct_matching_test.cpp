#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>
#include <plamatrix/tensor.h>
#include <plamatrix/tensor/ops/hct_matching.h>

namespace
{
    namespace pm = plamatrix;
    using pm::Index;

    TEST(HctMatching, RatioCollisionsAndStableOrientation)
    {
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kInt64)) continue;
            const auto vector = [&](std::vector<Index> values)
            {
                return pm::from_blob(values.data(), {Index(values.size())}, options).to(device, false, true);
            };
            const auto da = vector({-1, -1, 11, std::numeric_limits<Index>::min()});
            const auto db = vector({15, 15, 16, 17});
            const auto sa = vector({0, 0, 2, 3}), sb = vector({1, 1, 2, 3});
            pm::HctMatchGroup group{
                vector({3, 2, 1, 0}), vector({2, 0, 1, 3}),
                vector({2, 4, 4, 5, 1, 3, 1, 8}).view({4, 2}),
                vector({3, 0, 0, 1, 1, 0, 2, 3}).view({4, 2}),
                vector({1, 3, 1, 9, 0, 4, 0, 0}).view({4, 2}),
                vector({1, 0, 0, 2, 0, 2, 3, 0}).view({4, 2})};
            const auto run = [&](const std::vector<pm::HctMatchGroup>& groups, float ratio)
            {
                return pm::hct_match_candidates(da, sa, db, sb, groups, ratio);
            };
            for (int copies : {1, 2})
            {
                const auto out = run(std::vector<pm::HctMatchGroup>(copies, group), 0.8f);
                ASSERT_EQ(out.directional_count, 4 * copies);
                const auto pairs = out.pairs.cpu(), quality = out.quality.cpu();
                const Index expected[]{0, 1, 1, 0, 2, 2, 2, 2, 3, 3, 3, 3};
                const float scores[]{1, 1.f / 3, 1, 1.f / 3, 2, 0.5f};
                ASSERT_EQ(pairs.numel(), 12);
                ASSERT_EQ(quality.numel(), 6);
                EXPECT_TRUE(std::equal(expected, expected + 12, pairs.data_ptr<Index>()));
                EXPECT_TRUE(std::equal(scores, scores + 6, quality.data_ptr<float>()));
            }
            EXPECT_EQ(run({}, 0.8f).pairs.numel(), 0);
            EXPECT_THROW(run({group}, 1), std::invalid_argument);
            EXPECT_THROW(run({group, group, group}, 0.8f), std::invalid_argument);
            const auto original = group;
            group.first_rows = vector({4, 2, 1, 0});
            EXPECT_THROW(run({group}, 0.8f), std::invalid_argument);
            group = original;
            group.reverse_indices = vector({-1, 0, 0, 2, 0, 2, 3, 0}).view({4, 2});
            EXPECT_THROW(run({group}, 0.8f), std::invalid_argument);
            group.reverse_indices = group.reverse_indices.narrow(1, 0, 1);
            EXPECT_THROW(run({group}, 0.8f), std::invalid_argument);
        }
    }

    TEST(HctMatching, UnequalGroupsAcrossMergeTiles)
    {
        constexpr Index n = 4103;
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kInt64);
        std::vector<Index> rows(n), detectors(n), distances(n * 3), choices(n * 3);
        std::iota(rows.begin(), rows.end(), Index(0));
        for (Index i = 0; i < n; ++i)
        {
            detectors[i] = (n - i) * 1234567890123LL;
            distances[3*i] = i % 4;
            distances[3*i+1] = 5;
            choices[3*i] = i < n - 2 ? i : 0;
            choices[3*i+1] = i ? 0 : 1;
        }
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kInt64)) continue;
            const auto order = pm::from_blob(rows.data(), {n}, options).to(device);
            const auto ids = pm::from_blob(detectors.data(), {n}, options).to(device);
            const auto d = pm::from_blob(distances.data(), {n, 3}, options).to(device).narrow(1, 0, 2);
            const auto j = pm::from_blob(choices.data(), {n, 3}, options).to(device).narrow(1, 0, 2);
            const auto short_rows = order.narrow(0, 0, n - 2);
            pm::HctMatchGroup group{order, short_rows, d, j, d.narrow(0, 0, n - 2), j.narrow(0, 0, n - 2)};
            const auto out = pm::hct_match_candidates(ids, order, ids, order, {group}, 0.8f);
            // Forward queries 0, n-2 and n-1 collide. Reverse recovers row zero.
            ASSERT_EQ(out.directional_count, 2 * (n - 2) - 1);
            const auto pairs = out.pairs.cpu(), quality = out.quality.cpu();
            ASSERT_EQ(pairs.size(0), n - 2);
            for (Index i = 0; i < n - 2; ++i)
            {
                for (int k = 0; k < 4; ++k) ASSERT_EQ(pairs.data_ptr<Index>()[4*i+k], i);
                ASSERT_EQ(quality.data_ptr<float>()[2*i+1], float(i % 4) / 5);
            }
            group.forward_distances = group.reverse_distances = pm::zeros({n, 2}, order.options());
            group.reverse_distances = group.reverse_distances.narrow(0, 0, n - 2);
            const auto empty = pm::hct_match_candidates(ids, order, ids, order, {group}, 0.8f);
            EXPECT_EQ(empty.directional_count, 0);
            EXPECT_EQ(empty.pairs.numel(), 0);
            EXPECT_EQ(empty.quality.numel(), 0);
        }
    }

    TEST(HctMatching, LocalUpperMedianAndSharedRows)
    {
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        std::vector<float> a(80), b(80);
        std::vector<Index> indices(80);
        for (Index i = 0; i < 8; ++i)
        {
            for (int j = 0; j < 8; ++j)
            {
                indices[10*i + j] = (i + j) % 8;
                a[10*i + j] = b[10*i + j] = j < 2 ? 0.f : (i < 4 ? 1.f : (i == 4 ? 3.f : 12.f));
            }
        }
        // The upper middle fifth distance is 3. The last two rows have two shared neighbors,
        // and can use the secondary radius for the third.
        for (int j = 2; j < 8; ++j) b[60 + j] = b[70 + j] = 13.f;
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            const auto x = pm::from_blob(a.data(), {8, 10}, options).to(device).narrow(1, 0, 8);
            const auto y = pm::from_blob(b.data(), {8, 10}, options).to(device).narrow(1, 0, 8);
            const auto ids = pm::from_blob(indices.data(), {8, 10}, options.dtype(pm::kInt64))
                                 .to(device).narrow(1, 0, 8);
            const auto mask = pm::hct_local_mask(x, ids, y, ids, 0, 0).cpu();
            for (Index i = 0; i < 8; ++i) EXPECT_EQ(mask.data_ptr<bool>()[i], i < 6);
            const auto wide = pm::hct_local_mask(x, ids, y, ids, 13, 13).cpu();
            for (Index i = 0; i < 8; ++i) EXPECT_TRUE(wide.data_ptr<bool>()[i]);
            const auto small = x.narrow(0, 0, 7).narrow(1, 0, 7);
            const auto small_ids = ids.narrow(0, 0, 7).narrow(1, 0, 7);
            EXPECT_EQ(pm::hct_local_mask(small, small_ids, small, small_ids, 1, 1).nonzero().numel(), 0);
            EXPECT_THROW(pm::hct_local_mask(small, small, small, small_ids, 1, 1), std::invalid_argument);
            EXPECT_THROW(pm::hct_local_mask(x, ids, y, ids, -1, 1), std::invalid_argument);
            EXPECT_THROW(pm::hct_local_mask(x, ids, y, ids.narrow(1, 0, 7), 1, 1), std::invalid_argument);
        }
    }
}
