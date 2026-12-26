#include <placamera/frame_kernel.h>
#include <placamera/frame_kernel_bounds.h>
#include <placamera/frame_kernel_projection_bounds.h>
#include <placamera/frame_kernel_io.h>
#include "result_assertions.h"

#include <cmath>
#include <limits>
#include <type_traits>

namespace
{
    using namespace placamera::kernel;
    static_assert(std::is_standard_layout_v<Frame> && std::is_trivially_copyable_v<Frame>);

    PT_TEST(FrameKernel, SphereTestKeepsTangenciesAndUncertainInput)
    {
        Frame f{};
        f.center = {3,-1,2};
        Frustum fr{};
        PT_ASSERT_EQ(cameraFrustum(f, {-1,-1,1,1}, fr), Status::Ok);
        PT_EXPECT_TRUE(intersectsSphere(fr, {3,-1,3}, 0));
        PT_EXPECT_TRUE(intersectsSphere(fr, {5,-1,3}, std::sqrt(.5)));
        PT_EXPECT_FALSE(intersectsSphere(fr, {5,-1,3}, .7));
        PT_EXPECT_TRUE(intersectsSphere(fr, {5,-1,3}, .7, .01));
        PT_EXPECT_FALSE(intersectsSphere(fr, {3,-1,1}, 0));
        PT_EXPECT_TRUE(intersectsSphere(fr, {3,-1,1}, -1));
        fr.inward[3].x = std::numeric_limits<double>::quiet_NaN();
        PT_EXPECT_TRUE(intersectsSphere(fr, {3,-1,1}, 0));
    }

    PT_TEST(FrameKernel, ProjectionEnclosesSpatialPerturbations)
    {
        Frame f{};
        f.center = {2,3,4};
        f.worldToCamera[1] = .2;
        f.cameraToWorld[1] = -.2;
        f.lens.fx = 1200;
        f.lens.fy = 800;
        f.lens.mapping = Mapping::ObservedToIdeal;
        auto& d = f.lens.brown;
        d.aspect = 1.4;
        d.offsetX = -.6/d.aspect;
        d.offsetY = .8;
        d.k1 = -.02; d.k2 = .015; d.k3 = -.001;
        d.p1 = -.01; d.p2 = .006;
        d.affineX = .03; d.affineY = -.04;
        for (auto field : {Field::Metashape, Field::FixedDirection})
        {
            d.field = field;
            DistortionBound correction{};
            PT_ASSERT_EQ(distortionDerivativeBound(d, .6, correction), Status::Ok);
            for (int i = 0; i < 100; ++i)
            {
                const double x = .599*std::cos(i*.1), y = .599*std::sin(i*.1);
                Point2 a{}, b{};
                PT_ASSERT_EQ(undistort(f.lens, {x,y}, a), Status::Ok);
                PT_ASSERT_EQ(undistort(f.lens, {x+3e-6,y-4e-6}, b), Status::Ok);
                PT_EXPECT_TRUE(std::hypot(a.x-x, a.y-y) <= correction.displacement);
                PT_EXPECT_TRUE(std::hypot(b.x-a.x-3e-6,b.y-a.y+4e-6) <= 5e-6*correction.derivative);
            }
            for (auto model : {Projection::Pinhole, Projection::Equidistant})
            {
                f.lens.projection = model;
                ProjectionScaleBound bound{};
                PT_ASSERT_EQ(projectionScaleBound(f, {{1,2,9},{3,4,10}}, .125, bound), Status::Ok);
                PT_EXPECT_EQ(bound.minimumDepth, 4.875);
                double error{};
                PT_ASSERT_EQ(projectionErrorBound(bound, .05, error), Status::Ok);
                PT_EXPECT_TRUE(error > 0 && error < 30);
                for (double x : {1.,2.,3.})
                    for (double y : {2.,3.,4.})
                        for (double z : {9.,9.5,10.})
                        {
                            Point2 a{}, b{};
                            PT_ASSERT_EQ(project(f, {x,y,z}, a), Status::Ok);
                            PT_ASSERT_EQ(project(f, {x+.04,y+.03,z}, b), Status::Ok);
                            PT_EXPECT_TRUE(std::hypot(b.x-a.x,b.y-a.y) <= error);
                        }
            }
        }
    }

    PT_TEST(FrameKernel, FixedDirectionDerivativeAccountsForAspectAndQuarticOffset)
    {
        Brown d{};
        d.field = Field::FixedDirection;
        d.aspect = 2;
        d.offsetX = 0;
        d.offsetY = 1;
        d.p1 = 1;
        d.p2 = 3;
        // At (0.5,0), q = 4*x*x + y*y = 1 and d(q+3*q*q)/dx = 28.
        DistortionBound bound{};
        PT_ASSERT_EQ(distortionDerivativeBound(d, .5, bound), Status::Ok);
        PT_EXPECT_EQ(bound.displacement, 4);
        PT_EXPECT_EQ(bound.derivative, 28);
        d.p2 = std::numeric_limits<double>::infinity();
        PT_EXPECT_EQ(distortionDerivativeBound(d, .5, bound), Status::OutsideDomain);
        PT_EXPECT_EQ(bound.derivative, 28);
    }

    PT_TEST(FrameKernel, ScaleRejectsUnsupportedMappingsAndAccountsForBothSolves)
    {
        Frame f{};
        auto& l = f.lens;
        l.fx = 800;
        l.fy = 400;
        l.brown.field = Field::Metashape;
        l.brown.affineX = -.1;
        ProjectionScaleBound b{};
        const SpatialBounds box{{0,0,4},{0,0,5}};
        PT_EXPECT_FALSE(supportsProjectionScaleBound(l));
        PT_EXPECT_EQ(projectionScaleBound(f, box, 0, b), Status::OutsideDomain);
        l.mapping = Mapping::ObservedToIdeal;
        PT_ASSERT_EQ(projectionScaleBound(f, box, 0, b, {20, 1e-6}), Status::Ok);
        PT_EXPECT_NEAR(b.pixelsPerWorldUnit, 200/.9, 1e-12);
        PT_EXPECT_NEAR(b.inverseErrorPixels, 2e-6*std::sqrt(5.)/.9, 1e-18);
        l.skew = 1;
        PT_EXPECT_FALSE(supportsProjectionScaleBound(l));
        l.skew = 0;
        l.brown.k4 = .001;
        PT_EXPECT_FALSE(supportsProjectionScaleBound(l));
    }

    PT_TEST(FrameKernel, ScaleFailsClosedWithoutChangingOutput)
    {
        Frame f{};
        f.lens.fx = f.lens.fy = 200;
        ProjectionScaleBound b{};
        PT_ASSERT_EQ(projectionScaleBound(f, {{0,0,2},{0,0,4}}, 0, b), Status::Ok);
        PT_EXPECT_NEAR(b.pixelsPerWorldUnit, 100, 1e-10);
        PT_EXPECT_EQ(b.inverseErrorPixels, 0);
        PT_EXPECT_EQ(projectionScaleBound(f, {{0,0,1},{1,1,2}}, 1, b), Status::OutsideDomain);
        PT_EXPECT_EQ(projectionScaleBound(f, {{1,0,1},{0,1,2}}, 0, b), Status::InvalidArgument);
        f.lens.mapping = Mapping::ObservedToIdeal;
        f.lens.brown.field = Field::FixedDirection;
        f.lens.brown.p2 = 20;
        PT_EXPECT_EQ(projectionScaleBound(f, {{0,0,1},{1,1,2}}, 0, b), Status::OutsideDomain);
        f.lens.brown.aspect = 0;
        PT_EXPECT_EQ(projectionScaleBound(f, {{0,0,1},{1,1,2}}, 0, b), Status::InvalidArgument);
        PT_EXPECT_EQ(b.minimumDepth, 2);
        double error = 42;
        PT_EXPECT_EQ(projectionErrorBound(b, -1, error), Status::InvalidArgument);
        PT_EXPECT_EQ(error, 42);
    }

    PT_TEST(FrameKernel, FieldOfViewUsesWorldAnglesAndImageEdges)
    {
        Frame f{};
        f.lens.fx = f.lens.fy = 2;
        f.lens.cx = 1.5;
        f.lens.cy = 0.5;
        f.cameraToWorld[0] = 2;
        f.worldToCamera[0] = 0.5;
        const auto rect = imageRect(f, 4, 2);
        PT_EXPECT_EQ(rect.left, -0.5);
        PT_EXPECT_EQ(rect.bottom, 1.5);
        FieldOfView angles{};
        PT_ASSERT_EQ(fieldOfView(f, rect, angles), Status::Ok);
        PT_EXPECT_NEAR(angles.horizontal, 2*std::atan(2.), 1e-14);
        PT_EXPECT_NEAR(angles.vertical, 2*std::atan(0.5), 1e-14);
        PT_EXPECT_NEAR(angles.maxHalfAngle, std::atan(std::sqrt(4.25)), 1e-14);
        f.cameraToWorld[2] = 0.5;
        f.worldToCamera[2] = -0.25;
        PT_ASSERT_EQ(fieldOfView(f, rect, angles), Status::Ok);
        PT_EXPECT_NEAR(angles.horizontal, std::atan(2.5)+std::atan(1.5), 1e-14);
        const double saved = angles.maxHalfAngle;
        PT_EXPECT_EQ(fieldOfView(f, rect, angles, 0), Status::InvalidArgument);
        PT_EXPECT_EQ(fieldOfView(f, imageRect(f, 0, 2), angles), Status::InvalidArgument);
        PT_EXPECT_EQ(angles.maxHalfAngle, saved);
    }

    PT_TEST(FrameKernel, FrustumCoversCorrectedOffCentreSubwindow)
    {
        Frame f{};
        f.firstPixelCenter = 0.5;
        f.center = {1, 2, 3};
        f.cameraToWorld[1] = -0.2;
        f.worldToCamera[1] = 0.2;
        auto& l = f.lens;
        l.fx = 100; l.fy = 80; l.cx = 40; l.cy = 20;
        l.skew = 4; l.signY = -1;
        l.mapping = Mapping::ObservedToIdeal;
        auto& d = l.brown;
        d.aspect = 1.25; d.offsetX = -0.8; d.offsetY = 0.6;
        d.p1 = 0.02; d.p2 = -0.01; d.k1 = 0.03;
        d.affineX = -0.01; d.affineY = 0.02;
        for (auto field : {Field::FixedDirection, Field::Metashape, Field::OpenCv})
        {
            d.field = field;
            for (auto projection : {Projection::Pinhole, Projection::Equidistant})
            {
                l.projection = projection;
                Frustum frustum{};
                PT_ASSERT_EQ(cameraFrustum(f, {0, 30, 100, 70}, frustum), Status::Ok);
                PT_EXPECT_EQ(frustum.eye.z, f.center.z);
                for (int v = 30; v <= 70; v += 2)
                    for (int u = 0; u <= 100; u += 2)
                    {
                        Vec3 ray{};
                        PT_ASSERT_EQ(unproject(f, {double(u), double(v)}, ray), Status::Ok);
                        for (auto n : frustum.inward)
                        {
                            PT_EXPECT_NEAR(n.x*n.x+n.y*n.y+n.z*n.z, 1, 1e-14);
                            PT_EXPECT_TRUE(n.x*ray.x+n.y*ray.y+n.z*ray.z >= -1e-14);
                        }
                    }
            }
        }
    }

    PT_TEST(FrameKernel, NoCullingWhenTheBoundIsUnavailable)
    {
        Frame f{};
        Frustum output{};
        output.eye.x = 42;
        const auto rect = imageRect(f, 4, 4);
        f.lens.brown.k1 = 0.01;
        PT_EXPECT_EQ(cameraFrustum(f, rect, output), Status::OutsideDomain);
        f.lens = withoutDistortion(f.lens);
        f.lens.projection = Projection::Equidistant;
        PT_EXPECT_EQ(cameraFrustum(f, rect, output), Status::OutsideDomain);
        FieldOfView angles{};
        PT_EXPECT_EQ(fieldOfView(f, rect, angles), Status::OutsideDomain);
        f.lens.projection = Projection::Pinhole;
        f.cameraToWorld[8] = 0;
        PT_EXPECT_EQ(cameraFrustum(f, rect, output), Status::OutsideDomain);
        f.lens.fx = std::numeric_limits<double>::infinity();
        PT_EXPECT_EQ(cameraFrustum(f, rect, output), Status::InvalidArgument);
        PT_EXPECT_EQ(output.eye.x, 42.);
    }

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

    PT_TEST(FrameKernel, StrictRecordsPreserveMeasuredAxesAndBothAffineFormats)
    {
        using namespace placamera;
        const auto path = std::filesystem::path(PLACAMERA_TSAI_FIXTURE_DIR) / "physical_pinhole_01.tsai";
        TsaiRecord record;
        const auto frame = loadTsaiFrameKernel(path, TsaiValidation::Strict, &record);
        PLACAMERA_ASSERT_OK(frame);
        PT_EXPECT_EQ(record.model, TsaiModel::BrownConradyAffine);
        const auto modern = encodeTsai(record);
        PLACAMERA_ASSERT_OK(modern);
        PT_EXPECT_TRUE(modern->find("BrownConradyAffine") != std::string::npos);
        const auto legacy = encodeTsai(record, TsaiAffineFormat::LegacyExtensions);
        PLACAMERA_ASSERT_OK(legacy);
        PT_EXPECT_TRUE(legacy->find("sat_sim_ap1") != std::string::npos);
        for (const auto* text : {&modern.value(), &legacy.value()})
        {
            TsaiRecord decoded;
            const auto loaded = decodeTsai(*text, TsaiValidation::Strict, &decoded);
            PLACAMERA_ASSERT_OK(loaded);
            PT_EXPECT_EQ(decoded.rotation, record.rotation);
            PT_EXPECT_EQ(decoded.k1, record.k1);
            PT_EXPECT_EQ(decoded.ap2, record.ap2);
            PT_EXPECT_NEAR(loaded->lens.cx, frame->lens.cx, 1e-11);
        }
        const std::string base = "fu = 1\nfv = 1\ncu = 0\ncv = 0\nC = 0 0 0\nR = 1 0 0 0 1 0 0 0 1\n";
        PT_EXPECT_TRUE(decodeTsai(base + "TSAI\nk1 = 0\n"));
        for (const auto* block : {"Unknown", "NULL\nTSAI", "TSAI\nk1 = 0", "NULL\np1 = 1",
                                  "TSAI\nk1=0\nk2=0\np1=1\np2=0\np1=2"})
            PT_EXPECT_FALSE(decodeTsai(base + block, TsaiValidation::Strict));
        PT_EXPECT_FALSE(decodeTsai(base + "C = 1 2 3\nNULL", TsaiValidation::Strict));
        PT_EXPECT_FALSE(decodeTsai(base + "R = 1 2 3\nNULL", TsaiValidation::Strict));
        PT_EXPECT_FALSE(decodeTsai(base + "C = 1 2 bad\nNULL", TsaiValidation::Strict));
        const auto gridded = regridTsai(record, 3, 5, 2);
        PLACAMERA_ASSERT_OK(gridded);
        PT_EXPECT_EQ(gridded->k1, record.k1);
        PT_EXPECT_EQ(gridded->pitch, 2 * record.pitch);
        PT_EXPECT_NEAR(gridded->cu, record.cu - 3 * record.pitch, 1.e-13);
        PT_EXPECT_EQ(withoutDistortion(record).ap1, 0.);
        PT_EXPECT_EQ(withoutDistortion(record).projection, record.projection);
        record.pitch = 0;
        PT_EXPECT_FALSE(encodeTsai(record));
    }

    PT_TEST(FrameKernel, CroppingAndBinningPreservePixelCentres)
    {
        Frame frame{};
        frame.lens.cx = 99.25;
        frame.lens.cy = 42.75;
        frame.lens.fx = frame.lens.fy = 25;
        const auto original = frame;
        PT_ASSERT_EQ(regrid(frame, {2, 6, 8, .5}), Status::Ok);
        Vec3 a{}, b{};
        PT_ASSERT_EQ(unproject(frame, {.5, .5}, a), Status::Ok);
        PT_ASSERT_EQ(unproject(original, {5.5, 9.5}, b), Status::Ok);
        PT_EXPECT_NEAR(a.x, b.x, 1e-15);
        PT_EXPECT_NEAR(a.y, b.y, 1e-15);
        PT_EXPECT_EQ(regrid(frame, {0, 0, 0, .5}), Status::InvalidArgument);
        PT_EXPECT_EQ(frame.lens.fx, 25. / 8);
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
