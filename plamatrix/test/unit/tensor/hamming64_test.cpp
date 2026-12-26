#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <plamatrix/tensor.h>
#include <plamatrix/tensor/cuda_memory.h>

namespace
{
    namespace pm = plamatrix;
    using I = pm::Index;
    using Byte = std::uint8_t;
    using Entry = std::pair<I, I>;
    using Pair = std::array<Entry, 2>;
    constexpr auto metric = pm::DistanceMetric::Hamming;

    struct Hamming64 : testing::TestWithParam<pm::DeviceType>
    {
        void SetUp() override
        {
            if (!pm::isAvailable(GetParam(), pm::kUInt8) || !pm::isAvailable(GetParam(), pm::kInt64))
                GTEST_SKIP();
        }

        static I distance(const Byte* a, const Byte* b)
        {
            I d = 0;
            for (int i = 0; i < 64; ++i)
                for (int bit = 0; bit < 8; ++bit)
                    d += ((a[i] ^ b[i]) >> bit) & 1;
            return d;
        }

        static void insert(Pair& best, Entry candidate)
        {
            if (candidate < best[0])
            {
                best[1] = best[0];
                best[0] = candidate;
            }
            else if (candidate < best[1])
                best[1] = candidate;
        }

        static void check(const std::vector<pm::Tensor>& result, int slot, const std::vector<Pair>& expected)
        {
            const auto values = result[slot].cpu(), ids = result[slot + 1].cpu();
            ASSERT_EQ(values.dtype(), pm::kInt64);
            ASSERT_EQ(ids.dtype(), pm::kInt64);
            ASSERT_EQ(values.sizes(), (std::vector<I>{I(expected.size()), 2}));
            ASSERT_EQ(ids.sizes(), values.sizes());
            for (std::size_t i = 0; i < expected.size(); ++i)
                for (int k = 0; k < 2; ++k)
                {
                    ASSERT_EQ(values.data_ptr<I>()[i * 2 + k], expected[i][k].first) << i << "/" << k;
                    ASSERT_EQ(ids.data_ptr<I>()[i * 2 + k], expected[i][k].second) << i << "/" << k;
                }
        }

        void compare(int m, int n, int offset, int stride)
        {
            std::mt19937 rng(4231);
            std::vector<Byte> a(offset + m * stride), b(offset + n * stride);
            for (auto* data : {&a, &b})
                for (auto& v : *data) v = static_cast<Byte>(rng());
            if (m && n)
            {
                std::fill_n(a.data() + offset, 64, 0);
                std::fill_n(b.data() + offset, 64, 255);
            }
            if (m > 2) std::copy_n(a.data() + offset, 64, a.data() + offset + (m - 1) * stride);
            if (n > 2) std::copy_n(b.data() + offset, 64, b.data() + offset + (n - 1) * stride);
            const auto upload = [&](std::vector<Byte>& data, int count)
            {
                auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kUInt8);
                if (!count) return pm::empty({0, 64}, options.device(GetParam()));
                return pm::from_blob(data.data(), {I(data.size())}, options).to(GetParam())
                    .narrow(0, offset, count * stride).view({count, stride}).narrow(1, 0, 64);
            };
            auto x = upload(a, m), y = upload(b, n);
            pm::TensorStream stream(GetParam());
            auto both = stream.nearest2(x, y, metric, true);
            auto one = stream.nearest2(x, y, metric);
            auto all = stream.pairwiseDistance(x, y, metric).wait()[0].cpu();
            const Entry missing{std::numeric_limits<I>::max(), -1};
            std::vector<Pair> rows(m, {missing, missing}), cols(n, {missing, missing});
            ASSERT_EQ(all.sizes(), (std::vector<I>{m, n}));
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < n; ++j)
                {
                    const I value = distance(a.data() + offset + i * stride, b.data() + offset + j * stride);
                    ASSERT_EQ(all.data_ptr<I>()[i * n + j], value);
                    insert(rows[i], {value, j});
                    insert(cols[j], {value, i});
                }
            const auto out = both.wait(), forward = one.wait();
            ASSERT_EQ(out.size(), 4u);
            ASSERT_EQ(forward.size(), 2u);
            check(out, 0, rows);
            check(out, 2, cols);
            check(forward, 0, rows);
        }
    };

    TEST_P(Hamming64, MatrixForwardReverseTailsAndViewsMatchScalarBits)
    {
        compare(0, 17, 0, 64);
        compare(31, 0, 0, 64);
        compare(1, 1, 0, 64);
        compare(1, 65, 0, 64);
        compare(63, 1, 0, 64);
        compare(64, 128, 64, 64);
        compare(133, 199, 0, 64);
        compare(67, 127, 1, 64);
        compare(129, 33, 2, 71);
        compare(11, 4101, 0, 64);
        compare(4103, 9, 0, 64);
    }

    TEST_P(Hamming64, StableTiesAndMaximumDistanceAcrossBothChunkBoundaries)
    {
        if (GetParam() != pm::kCUDA) GTEST_SKIP();
        const auto opts = pm::TensorOptions().device(GetParam()).dtype(pm::kUInt8);
        auto x = pm::zeros({4103, 64}, opts), y = pm::full({4111, 64}, 255, opts);
        // Every normal query has two equally good targets in different chunks.
        // In the reverse direction there are also thousands of ties at distance 512.
        y.select(0, 63).fill_(0);
        y.select(0, 4098).fill_(0);
        auto result = pm::TensorStream(GetParam()).nearest2(x, y, metric, true).wait();
        check(result, 0, std::vector<Pair>(4103, {Entry{0, 63}, Entry{0, 4098}}));
        std::vector<Pair> backward(4111, {Entry{512, 0}, Entry{512, 1}});
        backward[63] = backward[4098] = {Entry{0, 0}, Entry{0, 1}};
        check(result, 2, backward);
    }

    TEST(Hamming64Jobs, OutstandingSearchesOwnScratchThroughWaitCancellationAndDestruction)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kUInt8) || !pm::isAvailable(pm::kCUDA, pm::kInt64)) GTEST_SKIP();
        pm::TensorStream a(pm::kCUDA), b(pm::kCUDA);
        const auto opts = pm::TensorOptions().device(pm::kCUDA).dtype(pm::kUInt8);
        const auto x = pm::zeros({513, 64}, opts);
        const auto y = pm::full({2049, 64}, 255, opts);
        const auto active = pm::cudaMemoryStats(x.device()).activeBytes;
        for (int repeat = 0; repeat < 3; ++repeat)
        {
            auto first = a.nearest2(x, y, metric, true);
            auto second = b.nearest2(y, y, metric, true);
            auto cancelled = a.nearest2(y, x, metric, true);
            ASSERT_TRUE(cancelled.cancel());
            { auto dropped = b.nearest2(x, x, metric, true); }
            EXPECT_THROW(cancelled.wait(), pm::TensorBatchCancelled);
            const auto out_b = second.wait(), out_a = first.wait();
            for (int slot : {0, 2})
            {
                Hamming64::check(out_a, slot, std::vector<Pair>(slot ? 2049 : 513, {Entry{512, 0}, Entry{512, 1}}));
                Hamming64::check(out_b, slot, std::vector<Pair>(2049, {Entry{0, 0}, Entry{0, 1}}));
            }
        }
        EXPECT_EQ(pm::cudaMemoryStats(x.device()).activeBytes, active);
    }

    INSTANTIATE_TEST_SUITE_P(CpuCuda, Hamming64, ::testing::Values(pm::kCPU, pm::kCUDA));
}
