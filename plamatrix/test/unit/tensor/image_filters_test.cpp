#include <cmath>
#include <cstring>
#include <vector>
#include <limits>
#include <gtest/gtest.h>
#include <plamatrix/tensor.h>
#include <plamatrix/tensor/cuda_memory.h>
#include <plamatrix/tensor/ops/image_filters.h>
#include <plamatrix/tensor/ops/image_descriptors.h>
#include <plamatrix/tensor/ops/image_keypoints.h>

namespace
{
    namespace pm = plamatrix;

    TEST(ImageKeypoints, CircularPeaksLimitAndEmpty)
    {
        float bins[108]{};
        for (int i = 0; i < 36; i += 3) bins[i] = 1;
        bins[36] = 4;
        bins[71] = 1;
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            const auto input = pm::from_blob(bins, {3,36}, options).to(device);
            const auto [mask, angles] = pm::orientation_peaks36(input);
            const auto m = mask.cpu(), a = angles.cpu();
            for (int i = 0; i < 108; ++i)
                EXPECT_EQ(m.data_ptr<bool>()[i], (i < 30 && i%3 == 0) || i == 36);
            EXPECT_GT(a.data_ptr<float>()[36], 3.f);
            EXPECT_EQ(pm::orientation_peaks36(input.narrow(0,0,0)).first.numel(), 0);
            EXPECT_THROW(pm::orientation_peaks36(input.narrow(1,0,35)), std::invalid_argument);
        }
    }

    TEST(ImageKeypoints, RefineSignedQuadratic)
    {
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        std::vector<float> data(5*64*64);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            for (float sign : {-1.f, 1.f})
            {
                for (int z = 0; z < 5; ++z)
                    for (int y = 0; y < 64; ++y)
                        for (int x = 0; x < 64; ++x)
                        {
                            const float dx = x-32.25f, dy = y-31.75f, dz = z-2.f;
                            data[(z*64+y)*64+x] = sign*(10-dx*dx-dy*dy-dz*dz);
                        }
                const auto volume = pm::from_blob(data.data(), {5,64,64}, options).to(device);
                const auto out = pm::hct_extrema(volume, 3).cpu();
                ASSERT_EQ(out.numel(), 9);
                const auto* p = out.data_ptr<float>();
                EXPECT_FLOAT_EQ(p[0], 32.75f);
                EXPECT_FLOAT_EQ(p[1], 32.25f);
                EXPECT_FLOAT_EQ(p[4], 30.f);
                EXPECT_EQ(p[5], 2);
                EXPECT_EQ(p[6], 3);
                EXPECT_EQ(p[7], sign);
                EXPECT_EQ(pm::hct_extrema(volume.narrow(1,0,4), 0).numel(), 0);
                EXPECT_THROW(pm::hct_extrema(volume, -1), std::invalid_argument);
            }
        }
    }

    TEST(ImageDescriptors, LaplacianLayersAndBorders)
    {
        float pixels[]{0,0,0,0, 0,1,0,0, 0,0,0,0};
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            auto image = pm::from_blob(pixels, {3,4}, options).to(device).transpose(0,1);
            const auto out = pm::laplacian_stack({image, image}, {1, 2}).cpu();
            ASSERT_EQ(out.numel(), 24);
            for (int i = 0; i < 24; ++i)
            {
                const int expected = i%12 == 4 ? 4 : (i%12 == 7 ? -1 : 0);
                EXPECT_EQ(out.data_ptr<float>()[i], expected * (1+i/12));
            }
            EXPECT_THROW(pm::laplacian_stack({image}, {}), std::invalid_argument);
            EXPECT_THROW(pm::laplacian_stack({image}, {NAN}), std::invalid_argument);
        }
    }

    TEST(ImageDescriptors, RampPackingAndInvalidFrames)
    {
        float pixels[41*41];
        for (int i = 0; i < 41*41; ++i) pixels[i] = float(i%41);
        float frames[]{20,20,1,0,7, 20,20,NAN,0,7};
        // Horizontal ramp: intensity comparisons depend only on cell columns.
        // Both derivative channels are constant, so all their comparisons are false.
        const unsigned char expected[64]{176,0,0,128,68,11,216,133,1,0,0,0,0,0,0,0,
                                         0,0,0,100,146,223,71,32,38,153,13,0,136,237,35,50};
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            const auto image = pm::from_blob(pixels, {41,41}, options).to(device);
            const auto points = pm::from_blob(frames, {2,5}, options).to(device);
            const auto out = pm::mldb498(image, points.narrow(1,0,4)).cpu();
            ASSERT_EQ(out.numel(), 128);
            for (int i = 0; i < 128; ++i)
                EXPECT_EQ(out.data_ptr<unsigned char>()[i], i < 64 ? expected[i] : 0);
            EXPECT_THROW(pm::mldb498(image, points), std::invalid_argument);
            EXPECT_EQ(pm::mldb498(image, points.narrow(1,0,4).narrow(0,0,0)).numel(), 0);
        }
    }

    TEST(ImageFilters, TiledGaussianAndStackMatchScalarBits)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kFloat32)) GTEST_SKIP();
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        for (const auto [h, w] : {std::pair{1, 1}, {2, 35}, {65, 1}, {31, 32}, {64, 128}, {259, 513}})
        {
            std::vector<float> pixels(h * (w + 1));
            for (int i = 0; i < int(pixels.size()); ++i)
                pixels[i] = float((i * 743 % 997) - 511) / 107.f;
            const auto image = pm::from_blob(pixels.data(), {h, w + 1}, options);
            const auto host = image.narrow(1, 1, w);
            const auto device = image.to(pm::kCUDA).narrow(1, 1, w);
            std::vector<pm::Tensor> cpu{host}, gpu{device};
            std::vector<float> gains{0.3f};
            for (int radius : {0, 1, 5, 7, 8, 10, 32})
            {
                SCOPED_TRACE(::testing::Message() << h << "x" << w << " radius " << radius);
                std::vector<double> weights(radius + 1);
                for (int i = 0; i <= radius; ++i) weights[i] = (i % 2 ? -0.3 : 0.5) / (i + 1);
                cpu.push_back(pm::symmetric_filter2d(host, weights));
                gpu.push_back(pm::symmetric_filter2d(device, weights));
                gains.push_back(-1.3f * (radius + 1));
                const auto result = gpu.back().cpu();
                EXPECT_EQ(std::memcmp(cpu.back().data_ptr<float>(), result.data_ptr<float>(),
                                      h * w * sizeof(float)), 0);
                const auto reference = pm::laplacian_stack(cpu, gains);
                const auto actual = pm::laplacian_stack(gpu, gains).cpu();
                EXPECT_EQ(std::memcmp(reference.data_ptr<float>(), actual.data_ptr<float>(),
                                      reference.numel() * sizeof(float)), 0);
            }
        }
    }

    TEST(ImageFilters, ChainRetainsEachPlaneAndReusesScratch)
    {
        const std::vector<std::vector<double>> filters{
            {0.25, 0.125}, std::vector<double>(6, 0.0625), {0.9, 0.1, -0.02}, std::vector<double>(11, 0.02)};
        std::vector<float> data(71 * 83);
        for (std::size_t i = 0; i < data.size(); ++i) data[i] = float(i % 53) / 19.f;
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            const auto image = pm::from_blob(data.data(), {71, 83}, options).to(device);
            const auto before = image.is_cuda() ? pm::cudaMemoryStats().allocations : 0;
            const auto outputs = pm::symmetric_filter2d_chain(image, filters);
            ASSERT_EQ(outputs.size(), filters.size());
            if (image.is_cuda())
                EXPECT_LE(pm::cudaMemoryStats().allocations - before, filters.size() + 1);
            auto ref = image;
            for (std::size_t i = 0; i < filters.size(); ++i)
            {
                ref = pm::symmetric_filter2d(ref, filters[i]);
                const auto a = outputs[i].cpu(), b = ref.cpu();
                EXPECT_EQ(std::memcmp(a.data_ptr<float>(), b.data_ptr<float>(), data.size() * sizeof(float)), 0);
            }
            EXPECT_TRUE(pm::symmetric_filter2d_chain(image, {}).empty());
            EXPECT_EQ(pm::symmetric_filter2d_chain(image.narrow(1, 0, 0), filters).back().numel(), 0);
            EXPECT_THROW(pm::symmetric_filter2d_chain(image, {{1.}, {NAN}}), std::invalid_argument);
        }
    }

    TEST(ImageFilters, HctRadiiNeedOnlyOutputStorage)
    {
        if (!pm::isAvailable(pm::kCUDA, pm::kFloat32)) GTEST_SKIP();
        const auto input = pm::zeros({513, 1025}, pm::TensorOptions().device(pm::kCUDA).dtype(pm::kFloat32));
        for (int radius : {5, 7, 8, 10})
        {
            const auto before = pm::cudaMemoryStats().allocations;
            const auto out = pm::symmetric_filter2d(input, std::vector<double>(radius + 1, 0.125));
            ASSERT_EQ(out.numel(), input.numel());
            EXPECT_EQ(pm::cudaMemoryStats().allocations - before, 1u);
        }
    }

    TEST(ImageFilters, SymmetricBorderAndStridedInput)
    {
        auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        float pixels[]{0, 1, 2, 3, 4, 5};
        const auto image = pm::from_blob(pixels, {2, 3}, options);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            const auto input = image.to(device).transpose(0, 1);
            const auto out = pm::symmetric_filter2d(input, {0.5f, 0.25f}).cpu();
            const float expected[]{1, 2.5f, 1.75f, 3.25f, 2.5f, 4};
            for (int i = 0; i < 6; ++i) EXPECT_EQ(out.data_ptr<float>()[i], expected[i]);
            EXPECT_THROW(pm::symmetric_filter2d(input, {}), std::invalid_argument);
            EXPECT_THROW(pm::symmetric_filter2d(input, {NAN}), std::invalid_argument);
        }
    }

    TEST(ImageFilters, SeparateProductRounding)
    {
        const float eps = std::numeric_limits<float>::epsilon();
        float pixels[]{0, -1, 1 + eps};
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            const auto input = pm::from_blob(pixels, {1, 3}, options).to(device);
            // (1 + eps) * (1 - eps) rounds to 1 before subtracting 1.
            const auto result = pm::symmetric_filter2d(input, {1, 1 - eps}).cpu();
            EXPECT_EQ(result.data_ptr<float>()[1], 0);
        }
    }

    TEST(ImageFilters, DoubleVerticalGradient)
    {
        double pixels[]{0, 0, 0, 1, 1, 1, 2, 2, 2};
        double frame[]{1.75, 1.25, 1};
        const auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat64);
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat64)) continue;
            const auto image = pm::from_blob(pixels, {3, 3}, options).to(device);
            const auto points = pm::from_blob(frame, {1, 3}, options).to(device);
            const auto chain = pm::symmetric_filter2d_chain(image.transpose(0, 1), {{0.5, 0.25}, {1.0}});
            ASSERT_EQ(chain.size(), 2u);
            const auto blurred = chain.back().cpu();
            for (int i = 0; i < 9; ++i)
                EXPECT_EQ(blurred.data_ptr<double>()[i], 0.25 + 0.75 * (i % 3));
            const auto filtered = pm::symmetric_filter2d(image, {1});
            const auto hist = pm::gradient_histogram36(filtered, points, 1, 0).cpu();
            for (int i = 0; i < 36; ++i)
                EXPECT_EQ(hist.data_ptr<double>()[i], i == 9 ? 2 : 0);
        }
    }

    TEST(ImageFilters, GradientDirectionBorderAndEmpty)
    {
        auto options = pm::TensorOptions().device(pm::kCPU).dtype(pm::kFloat32);
        float pixels[121];
        for (int i = 0; i < 121; ++i) pixels[i] = float(i % 11);
        float frames[]{5, 5, 1, 1, 1, 1, NAN, 5, 1};
        for (auto device : {pm::kCPU, pm::kCUDA})
        {
            if (!pm::isAvailable(device, pm::kFloat32)) continue;
            auto input = pm::from_blob(pixels, {11, 11}, options).to(device);
            auto points = pm::from_blob(frames, {3, 3}, options).to(device);
            auto hist = pm::gradient_histogram36(input, points, 1, 3).cpu();
            float expected = 0;
            for (int y = -3; y <= 3; ++y)
                for (int x = -3; x <= 3; ++x)
                    if (x*x + y*y <= 9) expected += 2 * std::exp(-0.5f * float(x*x + y*y));
            for (int i = 0; i < 108; ++i)
                EXPECT_NEAR(hist.data_ptr<float>()[i], i == 18 ? expected : 0, 1e-5);
            EXPECT_EQ(pm::gradient_histogram36(input, points.narrow(0, 0, 0), 1, 3).numel(), 0);
            EXPECT_THROW(pm::gradient_histogram36(input, points, 1, 21), std::invalid_argument);
        }
    }
}
