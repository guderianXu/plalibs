#include <algorithm>
#include <cmath>
#include <vector>

#include <gtest/gtest.h>
#include <plamatrix/tensor.h>
#include <plamatrix/tensor/ops/nearest_xy.h>

namespace
{
    namespace pm = plamatrix;

    TEST(NearestXY, ExactDistancesAndStableIndicesOnOffsetViews)
    {
        constexpr int rows = 133, count = 1031;
        std::vector<float> coordinates(count * 3);
        for (int i = 0; i < count; ++i)
        {
            coordinates[3 * i + 1] = float(i % 32) * 0.19f;
            coordinates[3 * i + 2] = float((i / 32) % 32) * 0.31f;
        }
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        auto data = pm::from_blob(coordinates.data(), {count, 3}, options);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            auto targets = data.to(device).narrow(1, 1, 2);
            auto queries = targets.narrow(0, 1, rows);
            for (int k : {1, 2, 8, 9, 10})
            {
                const auto [values, indices] = pm::nearest_xy(queries, targets, k);
                ASSERT_EQ(values.device(), targets.device());
                ASSERT_EQ(indices.device(), values.device());
                ASSERT_EQ(values.dtype(), pm::kFloat32);
                ASSERT_EQ(indices.dtype(), pm::kInt64);
                ASSERT_EQ(values.sizes(), (std::vector<pm::Index>{rows, k}));
                ASSERT_EQ(indices.sizes(), values.sizes());
                auto distances = values.cpu(), ids = indices.cpu();
                for (int q = 0; q < rows; ++q)
                {
                    std::vector<std::pair<float, int>> expected;
                    for (int i = 0; i < count; ++i)
                    {
                        const float dx = coordinates[3 * (q + 1) + 1] - coordinates[3 * i + 1];
                        const float dy = coordinates[3 * (q + 1) + 2] - coordinates[3 * i + 2];
                        const volatile float xx = dx * dx, yy = dy * dy;
                        expected.emplace_back(xx + yy, i);
                    }
                    std::partial_sort(expected.begin(), expected.begin() + k, expected.end());
                    for (int j = 0; j < k; ++j)
                    {
                        EXPECT_EQ(ids.data_ptr<pm::Index>()[q * k + j], expected[j].second);
                        EXPECT_EQ(distances.data_ptr<float>()[q * k + j], expected[j].first);
                    }
                }
            }
        }
    }

    TEST(NearestXY, EmptyQueriesInvalidShapesAndNonfiniteTargetOrder)
    {
        float data[]{NAN, 0, INFINITY, 0, 2, 0, -2, 0, NAN, 1};
        const auto cpu = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            const auto target = pm::from_blob(data, {5, 2}, cpu).to(device);
            const auto query = pm::zeros({1, 2}, target.options());
            const auto [values, indices] = pm::nearest_xy(query, target, 5);
            auto d = values.cpu(), ids = indices.cpu();
            const int expected[]{2, 3, 1, 0, 4};
            for (int i = 0; i < 5; ++i) EXPECT_EQ(ids.data_ptr<pm::Index>()[i], expected[i]);
            EXPECT_EQ(d.data_ptr<float>()[0], 4.f);
            EXPECT_TRUE(std::isinf(d.data_ptr<float>()[2]));
            EXPECT_TRUE(std::isnan(d.data_ptr<float>()[3]));
            auto empty = pm::nearest_xy(query.narrow(0, 0, 0), target, 5);
            EXPECT_EQ(std::get<0>(empty).numel(), 0);
            EXPECT_EQ(std::get<1>(empty).size(1), 5);
            EXPECT_THROW(pm::nearest_xy(query, target, 0), std::invalid_argument);
            EXPECT_THROW(pm::nearest_xy(query, target, 6), std::invalid_argument);
            EXPECT_THROW(pm::nearest_xy(query, pm::zeros({12, 2}, target.options()), 11), std::invalid_argument);
            EXPECT_THROW(pm::nearest_xy(query, target.select(1, 0), 1), std::invalid_argument);
            EXPECT_THROW(pm::nearest_xy(query.to(pm::kInt32), target, 1), std::invalid_argument);
            if (query.is_cuda()) EXPECT_THROW(pm::nearest_xy(query.cpu(), target, 1), std::invalid_argument);
        }
    }
}
