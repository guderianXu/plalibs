#pragma once

#include <cmath>
#include <type_traits>

#if defined(__CUDACC__)
#define PLACAMERA_HD __host__ __device__ inline
#else
#define PLACAMERA_HD inline
#endif

// C++17 / CUDA C++17. No allocation, exceptions, device pointers or runtime calls.
// Output arguments are assigned only on success. No raster clipping is performed.
namespace placamera::kernel
{
    struct Point2 { double x, y; };
    struct Vec3 { double x, y, z; };
    enum class Status : int { Ok, InvalidArgument, OutsideDomain, NonConvergence };
    enum class Projection : int { Pinhole, Equidistant };
    enum class Mapping : int { IdealToObserved, ObservedToIdeal };
    enum class LensComparison : int { Numeric, SignedZero };
    enum class Field : int { OpenCv, Metashape, FixedDirection };

    struct Options
    {
        int maximumIterations = 20;
        double tolerancePixels = 1e-10;
    };

    // Coefficients act on the normalized plane. For a fixed-direction field
    // offsetX = -sin(phi)/aspect and offsetY = cos(phi), evaluated once on the host.
    struct Brown
    {
        double k1 = 0, k2 = 0, k3 = 0, k4 = 0;
        double p1 = 0, p2 = 0, p3 = 0, p4 = 0;
        double affineX = 0, affineY = 0;
        double aspect = 1, offsetX = 0, offsetY = 1;
        Field field = Field::OpenCv;
    };

    struct Lens
    {
        double fx = 1, fy = 1, cx = 0, cy = 0, skew = 0;
        int signX = 1, signY = 1;
        Projection projection = Projection::Pinhole;
        Mapping mapping = Mapping::IdealToObserved;
        Brown brown{};
    };

    // Row-major inverse pair. Measured axes need not be exactly orthogonal.
    struct Frame
    {
        Lens lens{};
        Vec3 center{};
        // Metadata for constructing a raster grid. Projection never adds this offset.
        double firstPixelCenter = 0;
        double worldToCamera[9] = {1,0,0, 0,1,0, 0,0,1};
        double cameraToWorld[9] = {1,0,0, 0,1,0, 0,0,1};
    };

    static_assert(std::is_standard_layout_v<Frame> && std::is_trivially_copyable_v<Frame>);

    namespace detail
    {
        constexpr double pi = 3.14159265358979323846;

        PLACAMERA_HD bool finite(double v) noexcept
        {
#ifdef __CUDA_ARCH__
            return ::isfinite(v);
#else
            return std::isfinite(v);
#endif
        }

        PLACAMERA_HD bool valid(Point2 v) noexcept { return finite(v.x) && finite(v.y); }
        PLACAMERA_HD bool valid(Vec3 v) noexcept { return finite(v.x) && finite(v.y) && finite(v.z); }

        PLACAMERA_HD bool validRaster(const Lens& lens) noexcept
        {
            return (lens.projection == Projection::Pinhole || lens.projection == Projection::Equidistant) &&
                   (lens.signX == 1 || lens.signX == -1) && (lens.signY == 1 || lens.signY == -1) &&
                   finite(lens.cx) && finite(lens.cy);
        }

        PLACAMERA_HD Vec3 multiply(const double* m, Vec3 v) noexcept
        {
            return {m[0]*v.x + m[1]*v.y + m[2]*v.z,
                    m[3]*v.x + m[4]*v.y + m[5]*v.z,
                    m[6]*v.x + m[7]*v.y + m[8]*v.z};
        }

        PLACAMERA_HD Status normalize(Vec3 v, Vec3& result) noexcept
        {
            const double norm = ::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
            if (!(norm > 0) || !finite(norm))
                return Status::OutsideDomain;
            result = {v.x/norm, v.y/norm, v.z/norm};
            return Status::Ok;
        }

        // Shared with the full frame model. Keep each convention's evaluation
        // order to preserve the precision of imported calibration coefficients.
        PLACAMERA_HD Point2 evaluate(const Brown& d, double x, double y) noexcept
        {
            if (d.field == Field::FixedDirection)
            {
                const double u = d.aspect*x;
                const double q = u*u + y*y;
                const double radial = q*(d.k1 + q*(d.k2 + q*d.k3));
                const double offset = q*(d.p1 + q*d.p2);
                return {x + (x*radial + d.offsetX*offset), y + (y*radial + d.offsetY*offset)};
            }
            const double xx = x*x, yy = y*y, q = xx + yy, q2 = q*q;
            const double dr = d.k1*q + d.k2*q2 + d.k3*(q2*q) + d.k4*(q2*q2);
            if (d.field == Field::Metashape)
            {
                const double scale = 1 + d.p3*q + d.p4*q2;
                const double tx = (d.p1*(3*x*x + yy) + (d.p2 + d.p2)*x*y)*scale;
                const double ty = ((d.p1 + d.p1)*x*y + d.p2*(3*y*y + xx))*scale;
                return {x + (x*dr + tx) + d.affineX*x + d.affineY*y, y + (y*dr + ty)};
            }
            return {x*(1 + dr) + 2*d.p1*x*y + d.p2*(q + 2*xx) + d.affineX*x + d.affineY*y,
                    y*(1 + dr) + d.p1*(q + 2*yy) + 2*d.p2*x*y};
        }

        struct Jacobian { double xx, xy, yx, yy; };

        PLACAMERA_HD Jacobian derivative(const Brown& d, double x, double y) noexcept
        {
            if (d.field == Field::FixedDirection)
            {
                const double u = d.aspect*x;
                const double q = u*u + y*y;
                const double radial = 1 + q*(d.k1 + q*(d.k2 + q*d.k3));
                const double dr = d.k1 + q*(2*d.k2 + 3*q*d.k3);
                const double dp = d.p1 + 2*q*d.p2;
                const double tx = x*dr + d.offsetX*dp, ty = y*dr + d.offsetY*dp;
                const double qx = 2*d.aspect*d.aspect*x;
                return {radial + tx*qx, tx*2*y, ty*qx, radial + ty*2*y};
            }
            const bool meta = d.field == Field::Metashape;
            const double px = meta ? d.p1 : d.p2, py = meta ? d.p2 : d.p1;
            const double q = x*x + y*y;
            const double radial = 1 + q*(d.k1 + q*(d.k2 + q*(d.k3 + q*d.k4)));
            const double dr = 2*(d.k1 + q*(2*d.k2 + q*(3*d.k3 + 4*q*d.k4)));
            const double scale = meta ? 1 + q*(d.p3 + q*d.p4) : 1;
            const double ds = meta ? 2*(d.p3 + 2*q*d.p4) : 0;
            const double dot = 2*(px*x + py*y);
            const double tx = ds*(px*q + dot*x), ty = ds*(py*q + dot*y);
            const double off = dr*x*y + 2*scale*(py*x + px*y);
            return {radial + dr*x*x + scale*(dot + 4*px*x) + tx*x + d.affineX, off + tx*y + d.affineY,
                    off + ty*x, radial + dr*y*y + scale*(dot + 4*py*y) + ty*y};
        }

        PLACAMERA_HD bool validMapping(const Lens& lens) noexcept
        {
            const auto& d = lens.brown;
            return !((lens.mapping != Mapping::ObservedToIdeal && lens.mapping != Mapping::IdealToObserved) ||
                (d.field != Field::OpenCv && d.field != Field::Metashape && d.field != Field::FixedDirection) ||
                (d.field == Field::FixedDirection && (!(d.aspect > 0) || !finite(d.aspect))));
        }

        PLACAMERA_HD Point2 observedPoint(const Lens& lens, Point2 pixel) noexcept
        {
            const double y = lens.signY*(pixel.y - lens.cy)/lens.fy;
            const double x = (lens.signX*(pixel.x - lens.cx) - lens.skew*y)/lens.fx;
            return {x, y};
        }

        PLACAMERA_HD Status map(const Lens& lens, Point2 input, Mapping requested, Point2& output,
                                Options options) noexcept
        {
            if (!valid(input) || !(lens.fx > 0 && lens.fy > 0) || !finite(lens.fx) || !finite(lens.fy) ||
                !finite(lens.skew) || options.maximumIterations < 1 || !(options.tolerancePixels > 0) ||
                !finite(options.tolerancePixels))
                return Status::InvalidArgument;

            const auto& d = lens.brown;
            if (!validMapping(lens))
                return Status::InvalidArgument;
            if (lens.mapping == requested)
            {
                const Point2 point = evaluate(d, input.x, input.y);
                if (!valid(point))
                    return Status::OutsideDomain;
                output = point;
                return Status::Ok;
            }

            // Newton updates use normalized coordinates. Test the residual in pixels.
            Point2 p = input;
            for (int i = 0; i < options.maximumIterations; ++i)
            {
                const Point2 value = evaluate(d, p.x, p.y);
                if (!valid(value))
                    break;
                const double dx = value.x - input.x, dy = value.y - input.y;
                const double error = ::fmax(::fabs(lens.fx*dx + lens.skew*dy), ::fabs(lens.fy*dy));
                if (error <= options.tolerancePixels && (error <= 1e-12 || i + 1 == options.maximumIterations))
                {
                    output = p;
                    return Status::Ok;
                }
                const auto j = derivative(d, p.x, p.y);
                const double det = j.xx*j.yy - j.xy*j.yx;
                if (!finite(det) || ::fabs(det) < 1e-15)
                    break;
                p.x -= (j.yy*dx - j.xy*dy)/det;
                p.y -= (j.xx*dy - j.yx*dx)/det;
            }
            return Status::NonConvergence;
        }
    }

    // Crop offsets are in original pixels from the upper left image edge.
    // Binning preserves the centre of each square group of input pixels.
    struct PixelGrid
    {
        int left = 0, top = 0, binning = 1;
        double firstPixelCenter = 0.5;
    };

    // Keep the device update out of line. With CUDA 13.1 (sm_120) inlining
    // this operation on a copy of a kernel argument can retain the old fx.
#if defined(__CUDACC__)
    static __host__ __device__ __noinline__
#else
    inline
#endif
    Status regrid(Frame& frame, PixelGrid grid) noexcept
    {
        if (grid.left < 0 || grid.top < 0 || grid.binning < 1 ||
            (grid.firstPixelCenter != 0 && grid.firstPixelCenter != 0.5) ||
            (frame.firstPixelCenter != 0 && frame.firstPixelCenter != 0.5))
            return Status::InvalidArgument;
        auto& lens = frame.lens;
        const double bin = grid.binning;
        const double shift = (0.5 - frame.firstPixelCenter) + bin * (grid.firstPixelCenter - 0.5);
        const double cx = (lens.cx + (shift - grid.left)) / bin;
        const double cy = (lens.cy + (shift - grid.top)) / bin;
        const double fx = lens.fx / bin, fy = lens.fy / bin, skew = lens.skew / bin;
        if (!detail::validRaster(lens) || !(fx > 0 && fy > 0) || !detail::finite(cx) || !detail::finite(cy) ||
            !detail::finite(fx) || !detail::finite(fy) || !detail::finite(skew))
            return Status::InvalidArgument;
        lens.cx = cx;
        lens.cy = cy;
        lens.fx = fx;
        lens.fy = fy;
        lens.skew = skew;
        frame.firstPixelCenter = grid.firstPixelCenter;
        return Status::Ok;
    }

    // Active terms only. Metashape p3 and p4 scale the p1/p2 terms.
    PLACAMERA_HD bool hasDistortion(const Lens& lens) noexcept
    {
        const auto& d = lens.brown;
        return d.k1 || d.k2 || d.k3 || d.p1 || d.p2 ||
               (d.field != Field::FixedDirection && (d.k4 || d.affineX || d.affineY));
    }

    // Keep the original projection, mapping domain and pixel calibration.
    PLACAMERA_HD Lens withoutDistortion(Lens lens) noexcept
    {
        lens.brown = {};
        return lens;
    }

    // Exact field comparison for cache keys. No padding or tolerance is involved.
    PLACAMERA_HD bool sameLens(const Lens& a, const Lens& b,
                               LensComparison mode = LensComparison::Numeric) noexcept
    {
        const auto eq = [mode](double x, double y) {
            return x == y && (mode != LensComparison::SignedZero || x != 0.0 ||
                              ::copysign(1.0, x) == ::copysign(1.0, y));
        };
        const auto& x = a.brown;
        const auto& y = b.brown;
        return a.projection == b.projection && a.mapping == b.mapping && a.signX == b.signX &&
               a.signY == b.signY && eq(a.fx, b.fx) && eq(a.fy, b.fy) && eq(a.cx, b.cx) &&
               eq(a.cy, b.cy) && eq(a.skew, b.skew) && x.field == y.field &&
               eq(x.k1, y.k1) && eq(x.k2, y.k2) && eq(x.k3, y.k3) && eq(x.k4, y.k4) &&
               eq(x.p1, y.p1) && eq(x.p2, y.p2) && eq(x.p3, y.p3) && eq(x.p4, y.p4) &&
               eq(x.affineX, y.affineX) && eq(x.affineY, y.affineY) && eq(x.aspect, y.aspect) &&
               eq(x.offsetX, y.offsetX) && eq(x.offsetY, y.offsetY);
    }

    // Both functions operate in normalized camera-plane coordinates.
    PLACAMERA_HD Status distort(const Lens& lens, Point2 ideal, Point2& observed, Options options = {}) noexcept
    {
        return detail::map(lens, ideal, Mapping::IdealToObserved, observed, options);
    }

    PLACAMERA_HD Status undistort(const Lens& lens, Point2 observed, Point2& ideal, Options options = {}) noexcept
    {
        return detail::map(lens, observed, Mapping::ObservedToIdeal, ideal, options);
    }

    PLACAMERA_HD Status projectCamera(const Lens& lens, Vec3 v, Point2& pixel, Options options = {}) noexcept
    {
        if (!detail::valid(v) || !detail::validRaster(lens))
            return Status::InvalidArgument;
        Point2 plane{};
        if (lens.projection == Projection::Pinhole)
        {
            if (v.z <= 0)
                return Status::OutsideDomain;
            plane = {v.x/v.z, v.y/v.z};
        }
        else
        {
            const double r = ::hypot(v.x, v.y);
            if (v.z <= 0 && (r == 0 || lens.mapping == Mapping::ObservedToIdeal))
                return Status::OutsideDomain;
            const double theta = ::atan2(r, v.z);
            if (r > 0)
                plane = {(v.x/r)*theta, (v.y/r)*theta};
        }
        Point2 p{};
        const Status status = distort(lens, plane, p, options);
        if (status != Status::Ok)
            return status;
        const Point2 result{lens.cx + lens.signX*(lens.fx*p.x + lens.skew*p.y), lens.cy + lens.signY*lens.fy*p.y};
        if (!detail::valid(result))
            return Status::OutsideDomain;
        pixel = result;
        return Status::Ok;
    }

    PLACAMERA_HD Status unprojectCamera(const Lens& lens, Point2 pixel, Vec3& ray, Options options = {}) noexcept
    {
        if (!detail::validRaster(lens) || !(lens.fx > 0 && lens.fy > 0))
            return Status::InvalidArgument;
        Point2 p{};
        const Status status = undistort(lens, detail::observedPoint(lens, pixel), p, options);
        if (status != Status::Ok)
            return status;
        if (lens.projection == Projection::Pinhole)
            return detail::normalize({p.x, p.y, 1}, ray);
        const double r = ::hypot(p.x, p.y);
        const double limit = lens.mapping == Mapping::ObservedToIdeal ? detail::pi/2 : detail::pi;
        if (r >= limit)
            return Status::OutsideDomain;
        const double scale = r == 0 ? 1 : ::sin(r)/r;
        ray = {scale*p.x, scale*p.y, ::cos(r)};
        return Status::Ok;
    }

    // Transform a position in the same units as frame.center. Preserve signed
    // camera depth, including zero and negative values, without lens clipping.
    PLACAMERA_HD Status worldToCameraPoint(const Frame& frame, Vec3 point, Vec3& local) noexcept
    {
        const auto c = frame.center;
        const auto value = detail::multiply(frame.worldToCamera, {point.x-c.x, point.y-c.y, point.z-c.z});
        if (!detail::valid(value))
            return Status::InvalidArgument;
        local = value;
        return Status::Ok;
    }

    // Rotate an unscaled or unit camera bearing using the measured inverse.
    // The result is a world unit direction. Translation applies only to points.
    PLACAMERA_HD Status cameraToWorldDirection(const Frame& frame, Vec3 local, Vec3& direction) noexcept
    {
        if (!detail::valid(local))
            return Status::InvalidArgument;
        return detail::normalize(detail::multiply(frame.cameraToWorld, local), direction);
    }

    // The measured +Z axis is independent of the lens and frame centre.
    // For a skew basis, the third row of worldToCamera is a plane normal.
    PLACAMERA_HD Status opticalAxis(const Frame& frame, Vec3& direction) noexcept
    {
        return cameraToWorldDirection(frame, {0, 0, 1}, direction);
    }

    PLACAMERA_HD Status projectDirection(const Frame& frame, Vec3 direction, Point2& pixel, Options options = {}) noexcept
    {
        return projectCamera(frame.lens, detail::multiply(frame.worldToCamera, direction), pixel, options);
    }

    PLACAMERA_HD Status project(const Frame& frame, Vec3 point, Point2& pixel, Options options = {}) noexcept
    {
        Vec3 local{};
        const Status status = worldToCameraPoint(frame, point, local);
        if (status != Status::Ok)
            return status;
        return projectCamera(frame.lens, local, pixel, options);
    }

    // The world-space ray starts at frame.center.
    PLACAMERA_HD Status unproject(const Frame& frame, Point2 pixel, Vec3& direction, Options options = {}) noexcept
    {
        Vec3 local{};
        const Status status = unprojectCamera(frame.lens, pixel, local, options);
        if (status != Status::Ok)
            return status;
        return cameraToWorldDirection(frame, local, direction);
    }
}

#undef PLACAMERA_HD
