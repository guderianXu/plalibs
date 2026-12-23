#include <cmath>
#include <limits>
#include <gtest/gtest.h>
#include <plamatrix/tensor.h>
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
