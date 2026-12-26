#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include <gtest/gtest.h>
#include <plamatrix/tensor.h>
#include <plamatrix/tensor/ops/hct_selection.h>
#include <plamatrix/tensor/ops/hct_pyramid.h>
#include <plamatrix/tensor/ops/image_keypoints.h>
#include <plamatrix/tensor/cuda_memory.h>
#include <plamatrix/tensor/ops/image_descriptors.h>
#include <plamatrix/tensor/ops/image_filters.h>

namespace
{
    namespace pm = plamatrix;

    TEST(HctExtrema, BothSignsInOneTileAndOddDimensions)
    {
        // The opposite corner is outside the 19-point derivative stencil.
        constexpr int h = 81, w = 79;
        std::vector<float> data(5 * h * w);
        data[(1 * h + 32) * w + 32] = 5;
        data[(2 * h + 33) * w + 33] = -7;
        data[(3 * h + 42) * w + 45] = -9;
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            const auto volume = pm::from_blob(data.data(), {5, h, w}, options).to(device);
            const auto result = pm::hct_extrema(volume, 1).cpu();
            ASSERT_EQ(result.numel(), 27);
            const auto* p = result.data_ptr<float>();
            const float expected[][5]{{32.5f, 32.5f, 15, 1, 1}, {33.5f, 33.5f, 21, 2, -1},
                                       {45.5f, 42.5f, 27, 3, -1}};
            for (int i = 0; i < 3; ++i)
            {
                EXPECT_EQ(p[9*i], expected[i][0]);
                EXPECT_EQ(p[9*i+1], expected[i][1]);
                EXPECT_EQ(p[9*i+4], expected[i][2]);
                EXPECT_EQ(p[9*i+5], expected[i][3]);
                EXPECT_EQ(p[9*i+7], expected[i][4]);
            }
        }
    }

    TEST(HctExtrema, FusedResponsesPreserveEveryRow)
    {
        std::mt19937 rng(619);
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            for (const auto [h, w] : {std::pair{4, 12}, {5, 5}, {65, 69}, {80, 96}, {101, 129}, {511, 1025}})
            {
                SCOPED_TRACE(::testing::Message() << h << "x" << w);
                std::vector<float> pixels(5 * h * (w + 1));
                for (auto& v : pixels) v = float(rng() % 127) / 113.f;
                auto batch = pm::from_blob(pixels.data(), {5, h, w + 1}, options).to(device);
                std::vector<pm::Tensor> planes;
                const std::vector<float> gains{0.45f, 1.3f, -2.f, 2.25f, 0.1f};
                for (int i = 0; i < 5; ++i) planes.push_back(batch.select(0, i).narrow(1, 1, w));
                const auto ref = pm::hct_extrema(pm::laplacian_stack(planes, gains), 3).cpu();
                const auto out = pm::hct_laplacian_extrema(planes, gains, 3).cpu();
                ASSERT_EQ(out.sizes(), ref.sizes());
                if (w >= 65) ASSERT_GT(out.numel(), 0);
                if (ref.numel())
                    EXPECT_EQ(std::memcmp(ref.data_ptr<float>(), out.data_ptr<float>(),
                                          ref.numel() * sizeof(float)), 0);
                EXPECT_THROW(pm::hct_laplacian_extrema(planes, gains, -1), std::invalid_argument);
                EXPECT_THROW(pm::hct_laplacian_extrema(planes, {1}, 0), std::invalid_argument);
                planes.pop_back();
                EXPECT_THROW(pm::hct_laplacian_extrema(planes, {1, 1, 1, 1}, 0), std::invalid_argument);
            }
        }
    }

    TEST(HctExtrema, FusedFlatImageAvoidsResponseVolume)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kFloat32)) GTEST_SKIP();
        const auto flat = pm::zeros({1024, 1024}, pm::TensorOptions().device(pm::kCUDA).dtype(pm::kFloat32));
        const auto before = pm::cudaMemoryStats();
        EXPECT_EQ(pm::hct_laplacian_extrema({flat, flat, flat, flat, flat}, {1, 2, 3, 4, 5}, 0).numel(), 0);
        const auto after = pm::cudaMemoryStats();
        EXPECT_LE(after.peakActiveBytes, std::max(before.peakActiveBytes, before.activeBytes + 8 * 1024 * 1024));
        EXPECT_EQ(after.activeBytes, before.activeBytes);
    }

    TEST(HctExtrema, SparseVolumeScratchBound)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kFloat32)) GTEST_SKIP();
        const auto options = pm::TensorOptions().device(pm::kCUDA).dtype(pm::kFloat32);
        const auto volume = pm::zeros({5, 1024, 1024}, options);
        const auto before = pm::cudaMemoryStats();
        ASSERT_EQ(pm::hct_extrema(volume, 0).numel(), 0);
        const auto after = pm::cudaMemoryStats();
        // Allow earlier test cases to have established a higher context watermark.
        EXPECT_LE(after.peakActiveBytes, std::max(before.peakActiveBytes, before.activeBytes + 8 * 1024 * 1024));
        EXPECT_EQ(after.activeBytes, before.activeBytes);
    }

    TEST(HctPyramid, MixedOctavesMatchSinglePlaneOperatorsInInputOrder)
    {
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        // Interleaved octaves and levels. The extra column tests non-contiguous input.
        float rows[][10]{{18, 15, 1, 0.25f, 0, 1, 1}, {20, 20, 2, 0.1f, 0, 3, 0},
                         {17, 16, 1, -0.3f, 0, 2, 1}, {17, 16, 1, 0, 0, 1, 0},
                         {17, 16, 1, 0, 0, 3, 1}, {20, 20, 2, 1.5f, 0, 2, 0}};
        const int expected[]{3, 2, 4, 0, 5, 1};
        std::vector<float> pixels(6 * 65 * 65);
        for (std::size_t i = 0; i < pixels.size(); ++i) pixels[i] = float((i * 71 + i / 17) % 257) / 256;
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            std::vector<pm::Tensor> images;
            for (int k = 0; k < 6; ++k)
            {
                const int side = k < 3 ? 65 : 33;
                images.push_back(pm::from_blob(pixels.data() + 65 * 65 * k, {side, side}, options)
                                     .to(device).transpose(0, 1));
            }
            const auto points = pm::from_blob(&rows[0][0], {6, 10}, options).to(device).narrow(1, 0, 9);
            const auto hist = pm::hct_pyramid_histogram36(images, points).cpu();
            const auto desc = pm::hct_pyramid_mldb498(images, points).cpu();
            ASSERT_EQ(hist.numel(), 6 * 36);
            ASSERT_EQ(desc.numel(), 6 * 64);
            for (int i = 0; i < 6; ++i)
            {
                const auto row = points.narrow(0, i, 1);
                const auto& image = images[expected[i]];
                const auto h = pm::gradient_histogram36(image, row.narrow(1, 0, 3), 1.5, 20).cpu();
                const auto d = pm::mldb498(image, row.narrow(1, 0, 4)).cpu();
                EXPECT_TRUE(std::equal(h.data_ptr<float>(), h.data_ptr<float>() + 36,
                                       hist.data_ptr<float>() + i * 36)) << i;
                EXPECT_TRUE(std::equal(d.data_ptr<std::uint8_t>(), d.data_ptr<std::uint8_t>() + 64,
                                       desc.data_ptr<std::uint8_t>() + i * 64)) << i;
            }
        }
    }

    TEST(HctPyramid, RejectBadLayoutsAndZeroMissingLevels)
    {
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            const auto options = pm::TensorOptions().device(device).dtype(pm::kFloat32);
            const auto image = pm::ones({16, 16}, options);
            const std::vector<pm::Tensor> planes(3, image);
            const auto points = pm::ones({3, 9}, options);
            EXPECT_THROW(pm::hct_pyramid_histogram36({image}, points), std::invalid_argument);
            EXPECT_THROW(pm::hct_pyramid_mldb498(planes, points.narrow(1, 0, 8)), std::invalid_argument);
            EXPECT_EQ(pm::hct_pyramid_histogram36(planes, points.narrow(0, 0, 0)).numel(), 0);
            EXPECT_EQ(pm::hct_pyramid_mldb498(planes, points.narrow(0, 0, 0)).numel(), 0);
            EXPECT_EQ(pm::hct_pyramid_histogram36(planes, points).cpu().sum().item<float>(), 0);
            const auto out = pm::hct_pyramid_mldb498(planes, points).cpu();
            EXPECT_TRUE(std::all_of(out.data_ptr<std::uint8_t>(), out.data_ptr<std::uint8_t>() + out.numel(),
                                    [](auto value) { return value == 0; }));
        }
    }

    void checkRows(const pm::Tensor& rows, const std::vector<pm::Index>& expected)
    {
        ASSERT_EQ(rows.dim(), 1);
        ASSERT_EQ(rows.dtype(), pm::kInt64);
        ASSERT_EQ(rows.numel(), pm::Index(expected.size()));
        const auto host = rows.cpu();
        for (pm::Index i = 0; i < rows.numel(); ++i)
            ASSERT_EQ(host.data_ptr<pm::Index>()[i], expected[i]) << i;
    }

    TEST(HctSpatial, ExactTiesOrientationAndInvalidCells)
    {
        // Extra column makes a strided view. The last row is outside the grid.
        float data[][10]{{10, 10, 1, 0, 8, 1, 0, 1, 0, 0},
                         {10, 10, 1, 0, 8, 1, 0, 1, 0, 0},
                         {10, 10, 1, 1, 8, 1, 0, 1, 0, 0},
                         {10, 10, 1, 2, 8, 1, 0, -1, 0, 0},
                         {10, 10, 2, 0, 8, 1, 0, -1, 0, 0},
                         {64, 10, 2, 0, 9, 1, 0, 1, 0, 0}};
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            const auto rows = pm::from_blob(&data[0][0], {6, 10}, options).to(device).narrow(1, 0, 9);
            checkRows(pm::hct_spatial_indices(rows, 2, 64, 64, 1, false), {0, 4});
            checkRows(pm::hct_spatial_indices(rows, 2, 64, 64, 1, true), {2, 4});
            checkRows(pm::hct_spatial_indices(rows, 5, 64, 64, 1, true), {0, 1, 2, 3, 4});
            checkRows(pm::hct_spatial_indices(rows, 0, 64, 64, 1, false), {0, 1, 2, 3, 4, 5});
            checkRows(pm::hct_spatial_indices(rows.narrow(0, 0, 0), 1, 64, 64, 1, true), {});
            EXPECT_THROW(pm::hct_spatial_indices(rows, -1, 64, 64, 1, true), std::invalid_argument);
            EXPECT_THROW(pm::hct_spatial_indices(rows, 2, 0, 64, 1, true), std::invalid_argument);
            EXPECT_THROW(pm::hct_spatial_indices(rows, 2, 64, 64, NAN, true), std::invalid_argument);
        }
    }

    TEST(HctSpatial, RedistributeAcrossSparseGridInCellOrder)
    {
        // Limit 33 makes a 2x2 grid. Counts [1,20,0,20] give [1,16,0,16].
        // With limit 34, the earlier cell gets the extra row even though it occurs last.
        std::vector<float> data(41*9);
        for (int i = 0; i < 41; ++i)
        {
            data[i*9] = i == 0 ? 5.f : 32.f;
            data[i*9+1] = i > 0 && i <= 20 ? 32.f : 5.f;
            data[i*9+2] = 1;
            data[i*9+4] = float(i);
        }
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            const auto rows = pm::from_blob(data.data(), {41, 9}, options).to(device);
            for (int limit : {33, 34})
            {
                std::vector<pm::Index> expected{0};
                for (int i = 5; i <= 20; ++i) expected.push_back(i);
                for (int i = 25-(limit-33); i <= 40; ++i) expected.push_back(i);
                checkRows(pm::hct_spatial_indices(rows, limit, 64, 64, 1, true), expected);
            }
        }
    }
}
