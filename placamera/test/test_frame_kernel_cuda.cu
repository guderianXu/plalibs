#include <placamera/frame_kernel.h>
#include <placamera/frame_kernel_bounds.h>
#include <placamera/frame_kernel_projection_bounds.h>
#include <placamera/frame_kernel_io.h>
#include "result_assertions.h"

#include <cuda_runtime.h>

namespace frame_kernel_cuda_test
{
    using namespace placamera::kernel;

    struct Sample
    {
        Point2 pixel;
        Vec3 direction;
        Vec3 local;
        Vec3 fullRay;
        Point2 fullPixel;
        Vec3 axis;
        FieldOfView angles;
        Status boundStatus;
        bool inside;
        Status scaleStatus;
        double error;
        bool lensChecks;
        bool gridChecks;
        Status status;
    };

    __global__ void evaluateFrame(Frame frame, Sample* samples)
    {
        const int i = threadIdx.x;
        const Point2 input{0.5 + 255.875*(i%9), 0.5 + 255.875*(i/9)};
        Sample s{};
        Vec3 cached{};
        s.status = unprojectCamera(frame.lens, input, cached);
        if (s.status == Status::Ok)
            s.status = cameraToWorldDirection(frame, cached, s.direction);
        if (s.status == Status::Ok)
            s.status = worldToCameraPoint(frame, {1.25, -3, 7}, s.local);
        if (s.status == Status::Ok)
            s.status = projectDirection(frame, s.direction, s.pixel);
        if (s.status == Status::Ok)
            s.status = unproject(frame, input, s.fullRay);
        if (s.status == Status::Ok)
        {
            const auto c = frame.center;
            const auto r = s.fullRay;
            s.status = project(frame, {c.x + 100*r.x, c.y + 100*r.y, c.z + 100*r.z}, s.fullPixel);
        }
        if (s.status == Status::Ok)
            s.status = opticalAxis(frame, s.axis);
        const auto ideal = withoutDistortion(frame.lens);
        auto signedLens = ideal;
        signedLens.brown.k1 = -0.0;
        auto binned = frame;
        Vec3 shifted{};
        const double corner = frame.firstPixelCenter - 0.5;
        const auto valid = regrid(binned, {2, 6, 4, .5});
        s.gridChecks = valid == Status::Ok && binned.lens.fx == frame.lens.fx / 4 &&
            binned.lens.fy == frame.lens.fy / 4 &&
            unproject(binned, {(input.x - corner - 2) / 4, (input.y - corner - 6) / 4}, shifted) == Status::Ok &&
            ::fabs(shifted.x - s.fullRay.x) < 2.e-14 && ::fabs(shifted.y - s.fullRay.y) < 2.e-14 &&
            ::fabs(shifted.z - s.fullRay.z) < 2.e-14;
        s.lensChecks = hasDistortion(frame.lens) && !hasDistortion(ideal) &&
                       !sameLens(frame.lens, ideal) && sameLens(ideal, signedLens) &&
                       !sameLens(ideal, signedLens, LensComparison::SignedZero);
        const auto rect = imageRect(frame, 2048, 2048);
        if (i == 0 && s.status == Status::Ok)
            s.status = fieldOfView(frame, rect, s.angles);
        Frustum bounds{};
        s.boundStatus = cameraFrustum(frame, rect, bounds);
        const auto c = frame.center;
        const auto v = s.fullRay;
        s.inside = s.boundStatus != Status::Ok ||
            intersectsSphere(bounds, {c.x+v.x,c.y+v.y,c.z+v.z}, 0, 1e-8);
        const Vec3 point{c.x+100*v.x,c.y+100*v.y,c.z+100*v.z};
        ProjectionScaleBound scale{};
        s.scaleStatus = projectionScaleBound(frame, {point, point}, .01, scale);
        if (s.scaleStatus == Status::Ok)
            s.scaleStatus = projectionErrorBound(scale, .01, s.error);
        samples[i] = s;
    }

    void checkFrame(const Frame& frame)
    {
        Vec3 axis{};
        PT_ASSERT_EQ(opticalAxis(frame, axis), Status::Ok);
        Sample samples[81]{};
        Sample* device = nullptr;
        PT_ASSERT_EQ(cudaMalloc(&device, sizeof(samples)), cudaSuccess);
        evaluateFrame<<<1, 81>>>(frame, device);
        const auto launch = cudaGetLastError();
        const auto copy = cudaMemcpy(samples, device, sizeof(samples), cudaMemcpyDeviceToHost);
        const auto release = cudaFree(device);
        PT_ASSERT_EQ(launch, cudaSuccess);
        PT_ASSERT_EQ(copy, cudaSuccess);
        PT_ASSERT_EQ(release, cudaSuccess);
        FieldOfView angles{};
        PT_ASSERT_EQ(fieldOfView(frame, imageRect(frame, 2048, 2048), angles), Status::Ok);
        PT_EXPECT_NEAR(samples[0].angles.horizontal, angles.horizontal, 2e-14);
        PT_EXPECT_NEAR(samples[0].angles.vertical, angles.vertical, 2e-14);
        PT_EXPECT_NEAR(samples[0].angles.maxHalfAngle, angles.maxHalfAngle, 2e-14);
        for (int i = 0; i < 81; ++i)
        {
            PT_SCOPED_TRACE(i);
            const Point2 p{0.5 + 255.875*(i%9), 0.5 + 255.875*(i/9)};
            Vec3 cpu{};
            PT_ASSERT_EQ(unproject(frame, p, cpu), Status::Ok);
            PT_ASSERT_EQ(samples[i].status, Status::Ok);
            const auto expected = frame.lens.mapping == Mapping::ObservedToIdeal
                                  ? Status::Ok : Status::OutsideDomain;
            PT_EXPECT_EQ(samples[i].boundStatus, expected);
            PT_EXPECT_TRUE(samples[i].inside);
            const auto c = frame.center;
            const Vec3 point{c.x+100*cpu.x,c.y+100*cpu.y,c.z+100*cpu.z};
            ProjectionScaleBound scale{};
            const auto status = projectionScaleBound(frame, {point, point}, .01, scale);
            PT_EXPECT_EQ(samples[i].scaleStatus, status);
            if (i == 40 && expected == Status::Ok)
                PT_ASSERT_EQ(status, Status::Ok);
            if (status == Status::Ok)
            {
                double error{};
                PT_ASSERT_EQ(projectionErrorBound(scale, .01, error), Status::Ok);
                PT_EXPECT_NEAR(samples[i].error, error, 1e-11);
            }
            PT_EXPECT_TRUE(samples[i].lensChecks);
            PT_EXPECT_TRUE(samples[i].gridChecks);
            PT_EXPECT_NEAR(samples[i].axis.x, axis.x, 2e-14);
            PT_EXPECT_NEAR(samples[i].axis.y, axis.y, 2e-14);
            PT_EXPECT_NEAR(samples[i].axis.z, axis.z, 2e-14);
            Vec3 local{};
            PT_ASSERT_EQ(worldToCameraPoint(frame, {1.25, -3, 7}, local), Status::Ok);
            PT_EXPECT_NEAR(samples[i].local.x, local.x, 2e-14);
            PT_EXPECT_NEAR(samples[i].local.y, local.y, 2e-14);
            PT_EXPECT_NEAR(samples[i].local.z, local.z, 2e-14);
            PT_EXPECT_NEAR(samples[i].direction.x, cpu.x, 2e-14);
            PT_EXPECT_NEAR(samples[i].direction.y, cpu.y, 2e-14);
            PT_EXPECT_NEAR(samples[i].direction.z, cpu.z, 2e-14);
            PT_EXPECT_NEAR(samples[i].fullRay.x, cpu.x, 2e-14);
            PT_EXPECT_NEAR(samples[i].fullRay.y, cpu.y, 2e-14);
            PT_EXPECT_NEAR(samples[i].fullRay.z, cpu.z, 2e-14);
            PT_EXPECT_NEAR(samples[i].fullPixel.x, p.x, 1e-9);
            PT_EXPECT_NEAR(samples[i].fullPixel.y, p.y, 1e-9);
            PT_EXPECT_NEAR(samples[i].pixel.x, p.x, 1e-9);
            PT_EXPECT_NEAR(samples[i].pixel.y, p.y, 1e-9);
        }
    }

    PT_TEST(FrameKernelCuda, MatchesHostRaysAndReprojectsOnDevice)
    {
        int devices = 0;
        const auto status = cudaGetDeviceCount(&devices);
        if (status == cudaErrorNoDevice || (status == cudaSuccess && devices == 0))
            PT_SKIP("No CUDA device");
        PT_ASSERT_EQ(status, cudaSuccess);
        for (const auto file : {"physical_pinhole_01.tsai", "physical_pinhole_02.tsai",
                                "physical_equidistant_fisheye_01.tsai", "physical_equidistant_fisheye_02.tsai"})
        {
            PT_SCOPED_TRACE(file);
            const auto packed = placamera::loadTsaiFrameKernel(std::filesystem::path(PLACAMERA_TSAI_FIXTURE_DIR) / file);
            PLACAMERA_ASSERT_OK(packed);
            checkFrame(packed.value());
        }

        Frame frame{};
        frame.center = {3, 4, 5};
        frame.lens.fx = 2400;
        frame.lens.fy = 2000;
        frame.lens.cx = 1024;
        frame.lens.cy = 1024;
        frame.lens.mapping = Mapping::ObservedToIdeal;
        auto& d = frame.lens.brown;
        d.field = Field::FixedDirection;
        d.aspect = 1.2;
        d.offsetX = -0.6/d.aspect;
        d.offsetY = 0.8;
        d.p1 = 0.001;
        d.p2 = -0.002;
        d.k1 = -0.02;
        checkFrame(frame);
        frame.lens.mapping = Mapping::IdealToObserved;
        d.field = Field::OpenCv;
        checkFrame(frame);
    }
}
