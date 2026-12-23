#include <placamera/frame_kernel.h>
#include <placamera/frame_kernel_io.h>
#include "result_assertions.h"

#include <cmath>
#include <limits>
#include <type_traits>

namespace
{
    using namespace placamera::kernel;
    static_assert(std::is_standard_layout_v<Frame> && std::is_trivially_copyable_v<Frame>);

    PT_TEST(FrameKernel, OpticalAxisFollowsTheMeasuredInverse)
    {
        Frame frame{};
        frame.center = {2, 4, -1};
        frame.lens.cx = 30;
        frame.lens.brown.p1 = 0.1;
        frame.cameraToWorld[2] = 3;
        frame.cameraToWorld[8] = 4;
        frame.worldToCamera[2] = -0.75;
        frame.worldToCamera[8] = 0.25;
        Vec3 axis{};
        PT_ASSERT_EQ(opticalAxis(frame, axis), Status::Ok);
        PT_EXPECT_NEAR(axis.x, 0.6, 1e-15);
        PT_EXPECT_EQ(axis.y, 0.0);
        PT_EXPECT_NEAR(axis.z, 0.8, 1e-15);
        frame.cameraToWorld[2] = frame.cameraToWorld[8] = 0;
        PT_EXPECT_EQ(opticalAxis(frame, axis), Status::OutsideDomain);
        PT_EXPECT_NEAR(axis.z, 0.8, 1e-15);
    }

    PT_TEST(FrameKernel, DisablingCorrectionPreservesTheRasterAndProjection)
    {
        Lens lens{};
        lens.projection = Projection::Equidistant;
        lens.mapping = Mapping::ObservedToIdeal;
        lens.fx = 10;
        lens.fy = 12;
        lens.skew = 0.2;
        lens.signY = -1;
        lens.cx = 7;
        lens.cy = 4;
        PT_EXPECT_FALSE(hasDistortion(lens));
        for (Field field : {Field::OpenCv, Field::Metashape, Field::FixedDirection})
        {
            Lens calibrated = lens;
            calibrated.brown.field = field;
            calibrated.brown.p2 = 0.02;
            PT_EXPECT_TRUE(hasDistortion(calibrated));
            const Lens ideal = withoutDistortion(calibrated);
            PT_EXPECT_FALSE(hasDistortion(ideal));
            PT_EXPECT_TRUE(sameLens(ideal, lens));
            PT_EXPECT_FALSE(sameLens(ideal, calibrated));
            PT_EXPECT_EQ(calibrated.brown.p2, 0.02);
        }
        lens.brown.field = Field::Metashape;
        lens.brown.p3 = 0.1; // Only scales nonzero tangential terms.
        PT_EXPECT_FALSE(hasDistortion(lens));
        lens.brown.affineY = 0.01;
        PT_EXPECT_TRUE(hasDistortion(lens));
        lens.brown.field = Field::FixedDirection;
        PT_EXPECT_FALSE(hasDistortion(lens));
    }

    PT_TEST(FrameKernel, LensComparisonSupportsSignedZeroAndModelMetadata)
    {
        Lens a{}, b{};
        b.brown.p1 = -0.0;
        PT_EXPECT_TRUE(sameLens(a, b));
        PT_EXPECT_FALSE(sameLens(a, b, LensComparison::SignedZero));
        b.brown.offsetX = 1;
        PT_EXPECT_FALSE(sameLens(a, b));
        b = a;
        b.brown.p4 = 2;
        PT_EXPECT_FALSE(sameLens(a, b));
        b = a;
        b.mapping = Mapping::ObservedToIdeal;
        PT_EXPECT_FALSE(sameLens(a, b));
        b = a;
        b.cx = std::numeric_limits<double>::quiet_NaN();
        PT_EXPECT_FALSE(sameLens(b, b));
    }

    PT_TEST(FrameKernel, PointsKeepSignedDepthAndDirectionsIgnoreTranslation)
    {
        Frame frame{};
        frame.center = {10, -7, 3};
        // The inverse of a measured basis need not equal its transpose.
        frame.worldToCamera[1] = 0.25;
        frame.cameraToWorld[1] = -0.25;
        Vec3 local{}, ray{};
        PT_ASSERT_EQ(worldToCameraPoint(frame, {12, -3, 1}, local), Status::Ok);
        PT_EXPECT_EQ(local.x, 3.0);
        PT_EXPECT_EQ(local.y, 4.0);
        PT_EXPECT_EQ(local.z, -2.0);
        PT_ASSERT_EQ(cameraToWorldDirection(frame, local, ray), Status::Ok);
        const double n = std::sqrt(24.0);
        PT_EXPECT_NEAR(ray.x, 2.0/n, 1e-15);
        PT_EXPECT_NEAR(ray.y, 4.0/n, 1e-15);
        PT_EXPECT_NEAR(ray.z, -2.0/n, 1e-15);
        PT_ASSERT_EQ(worldToCameraPoint(frame, frame.center, local), Status::Ok);
        PT_EXPECT_EQ(local.z, 0.0);
        PT_EXPECT_EQ(cameraToWorldDirection(frame, local, ray), Status::OutsideDomain);
        PT_EXPECT_NEAR(ray.x, 2.0/n, 1e-15);
    }

    PT_TEST(FrameKernel, InvalidTransformsPreserveOutput)
    {
        Frame frame{};
        Vec3 result{7, 8, 9};
        const Vec3 invalid{0, std::numeric_limits<double>::infinity(), 1};
        PT_EXPECT_EQ(worldToCameraPoint(frame, invalid, result), Status::InvalidArgument);
        PT_EXPECT_EQ(cameraToWorldDirection(frame, invalid, result), Status::InvalidArgument);
        frame.center = invalid;
        PT_EXPECT_EQ(worldToCameraPoint(frame, {0, 0, 1}, result), Status::InvalidArgument);
        frame.cameraToWorld[8] = 0;
        PT_EXPECT_EQ(cameraToWorldDirection(frame, {0, 0, 1}, result), Status::OutsideDomain);
        PT_EXPECT_EQ(result.x, 7.0);
        PT_EXPECT_EQ(result.y, 8.0);
        PT_EXPECT_EQ(result.z, 9.0);
    }

    PT_TEST(FrameKernel, PinholeAndEquidistantUseTheSameRasterCoordinates)
    {
        Frame camera{};
        camera.center = {3, 4, 5};
        camera.lens.fx = camera.lens.fy = 1000;
        camera.lens.cx = 500;
        camera.lens.cy = 300;
        for (const auto projection : {Projection::Pinhole, Projection::Equidistant})
        {
            camera.lens.projection = projection;
            const double x = projection == Projection::Pinhole ? 0.4 : std::tan(0.4);
            Point2 pixel{};
            PT_ASSERT_EQ(project(camera, {3 + x, 4, 6}, pixel), Status::Ok);
            PT_EXPECT_NEAR(pixel.x, 900, 1e-10);
            PT_EXPECT_NEAR(pixel.y, 300, 1e-10);
            Vec3 ray{};
            PT_ASSERT_EQ(unproject(camera, pixel, ray), Status::Ok);
            PT_EXPECT_NEAR(ray.x / ray.z, x, 1e-14);
            PT_EXPECT_NEAR(ray.y, 0, 1e-14);
            PT_EXPECT_NEAR(ray.x*ray.x + ray.z*ray.z, 1, 1e-14);
        }
    }

    PT_TEST(FrameKernel, InvertsBothPolynomialDirectionsAndReportsFailures)
    {
        Lens lens{};
        lens.fx = 1200;
        lens.fy = 900;
        lens.skew = 3;
        lens.brown.affineX = 0.02;
        lens.brown.affineY = -0.01;
        for (const auto mapping : {Mapping::IdealToObserved, Mapping::ObservedToIdeal})
        {
            lens.mapping = mapping;
            const Point2 ideal{mapping == Mapping::IdealToObserved ? 0.3 : 0.305, 0.1};
            Point2 measured{}, copy{};
            PT_ASSERT_EQ(distort(lens, ideal, measured), Status::Ok);
            PT_EXPECT_NEAR(measured.x, mapping == Mapping::IdealToObserved ? 0.305 : 0.3, 1e-14);
            PT_ASSERT_EQ(undistort(lens, measured, copy), Status::Ok);
            PT_EXPECT_NEAR(copy.x, ideal.x, 1e-14);
        }
        Point2 p{17, 19};
        auto invalid = lens;
        invalid.signY = 0;
        PT_EXPECT_EQ(projectCamera(invalid, {0, 0, 1}, p), Status::InvalidArgument);
        invalid = lens;
        invalid.projection = static_cast<Projection>(99);
        PT_EXPECT_EQ(projectCamera(invalid, {0, 0, 1}, p), Status::InvalidArgument);
        invalid = lens;
        invalid.brown.affineX = -1;
        PT_EXPECT_EQ(distort(invalid, {0.5, 0.2}, p), Status::NonConvergence);
        PT_EXPECT_EQ(distort(lens, {0.5, 0.2}, p, {1, 1e-9}), Status::NonConvergence);
        PT_EXPECT_EQ(p.x, 17);
        PT_EXPECT_EQ(projectCamera(lens, {0, 0, -1}, p), Status::OutsideDomain);
        Vec3 ray{};
        lens.projection = Projection::Equidistant;
        PT_EXPECT_EQ(unprojectCamera(lens, {2000, 0}, ray), Status::OutsideDomain);
        PT_EXPECT_EQ(unprojectCamera(lens, {std::numeric_limits<double>::quiet_NaN(), 0}, ray), Status::InvalidArgument);
        lens.fx = 0;
        PT_EXPECT_EQ(unprojectCamera(lens, {0, 0}, ray), Status::InvalidArgument);
    }

    PT_TEST(FrameKernel, ReadsPhysicalCamerasFromCpp17)
    {
        const auto input = std::filesystem::path(PLACAMERA_TSAI_FIXTURE_DIR);
        const auto loaded = placamera::loadTsaiFrameKernel(input / "physical_pinhole_01.tsai");
        PLACAMERA_ASSERT_OK(loaded);
        PT_EXPECT_EQ(loaded->firstPixelCenter, 0.5);
        Vec3 ray{};
        PT_ASSERT_EQ(unproject(loaded.value(), {0.5, 2047.5}, ray), Status::Ok);
        PT_EXPECT_NEAR(ray.x, -0.65031748479265816, 2e-14);
        PT_EXPECT_NEAR(ray.y, 0.38330234399462643, 2e-14);
        PT_EXPECT_NEAR(ray.z, 0.65587078152725775, 2e-14);
        PT_EXPECT_FALSE(placamera::loadTsaiFrameKernel(input / "missing.tsai"));
    }
}
