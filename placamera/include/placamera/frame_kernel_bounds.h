#pragma once

#include <placamera/frame_kernel.h>

#if defined(__CUDACC__)
#define PLACAMERA_BOUNDS_HD __host__ __device__ inline
#else
#define PLACAMERA_BOUNDS_HD inline
#endif

namespace placamera::kernel
{
    // Continuous pixel coordinates of the outer edges, including any crop offset.
    struct PixelRect { double left, top, right, bottom; };

    PLACAMERA_BOUNDS_HD PixelRect imageRect(const Frame& frame, int width, int height) noexcept
    {
        const double edge = frame.firstPixelCenter - 0.5;
        return {edge, edge, edge + width, edge + height};
    }

    // Radians in world space. The two full angles join opposite edge midpoints.
    // The maximum is sampled relative to the optical axis, not a culling bound.
    struct FieldOfView { double horizontal, vertical, maxHalfAngle; };
    struct RayBounds { double minX, minY, maxX, maxY; };
    struct Frustum { Vec3 eye; Vec3 inward[4]; };

    // Conservative plane test. A true result includes tangencies and uncertain
    // inputs. Radius and optional outward padding use the frame's world units.
    PLACAMERA_BOUNDS_HD bool intersectsSphere(const Frustum& view, Vec3 center, double radius,
                                             double padding = 0) noexcept
    {
        const Vec3 delta{center.x-view.eye.x, center.y-view.eye.y, center.z-view.eye.z};
        if (!detail::valid(delta) || !(radius >= 0 && padding >= 0) || !detail::finite(radius+padding))
            return true;
        bool keep = true;
        for (const auto& n : view.inward)
        {
            const double distance = n.x*delta.x + n.y*delta.y + n.z*delta.z;
            const double length = ::sqrt(n.x*n.x + n.y*n.y + n.z*n.z);
            if (!detail::finite(distance) || !detail::finite(length) || !(length > 0))
                return true;
            const double roundoff = 1e-14*(::fabs(n.x*delta.x)+::fabs(n.y*delta.y)+::fabs(n.z*delta.z));
            if (distance < -(radius+padding)*length-roundoff)
                keep = false;
        }
        return keep;
    }

    namespace detail
    {
        PLACAMERA_BOUNDS_HD bool validRect(PixelRect r) noexcept
        {
            return r.left < r.right && r.top < r.bottom &&
                   finite(r.right-r.left) && finite(r.bottom-r.top);
        }

        PLACAMERA_BOUNDS_HD Vec3 cross(Vec3 a, Vec3 b) noexcept
        {
            return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
        }

        PLACAMERA_BOUNDS_HD double dot(Vec3 a, Vec3 b) noexcept
        {
            return a.x*b.x + a.y*b.y + a.z*b.z;
        }

        PLACAMERA_BOUNDS_HD double angle(Vec3 a, Vec3 b) noexcept
        {
            const auto n = cross(a, b);
            return ::atan2(::sqrt(dot(n, n)), dot(a, b));
        }

        // Keep the forward-domain check in camera space. Measured axes can be
        // non-orthogonal, so the angle must be measured after both transforms.
        PLACAMERA_BOUNDS_HD Status edgeRay(const Frame& frame, Point2 pixel, Vec3& ray) noexcept
        {
            Vec3 local{};
            const auto status = unprojectCamera(frame.lens, pixel, local);
            if (status != Status::Ok)
                return status;
            if (!(local.z > 0))
                return Status::OutsideDomain;
            return cameraToWorldDirection(frame, local, ray);
        }
    }

    // Sample each edge in equal intervals, always including corners and midpoints.
    // Failure leaves the caller's result unchanged, as for the projection kernel.
    PLACAMERA_BOUNDS_HD Status fieldOfView(const Frame& frame, PixelRect r, FieldOfView& result,
                                           int segments = 128) noexcept
    {
        if (!detail::validRect(r) || segments < 1)
            return Status::InvalidArgument;
        Vec3 axis{};
        const auto status = opticalAxis(frame, axis);
        if (status != Status::Ok)
            return status;
        FieldOfView fov{};
        for (int i = 0; i <= segments; ++i)
        {
            // Use the last iteration for the midpoints. Each prior iteration
            // samples the four edges clockwise, counting every corner once.
            const double t = i == segments ? 0.5 : double(i)/segments;
            const double dx = t*(r.right-r.left), dy = t*(r.bottom-r.top);
            const Point2 pixels[] = {{r.left+dx, r.top}, {r.right, r.top+dy},
                                     {r.right-dx, r.bottom}, {r.left, r.bottom-dy}};
            Vec3 rays[4]{};
            for (int j = 0; j < 4; ++j)
            {
                const auto s = detail::edgeRay(frame, pixels[j], rays[j]);
                if (s != Status::Ok)
                    return s;
                if (!(detail::dot(axis, rays[j]) > 0))
                    return Status::OutsideDomain;
                fov.maxHalfAngle = ::fmax(fov.maxHalfAngle, detail::angle(axis, rays[j]));
            }
            if (i == segments)
            {
                fov.horizontal = detail::angle(rays[1], rays[3]);
                fov.vertical = detail::angle(rays[0], rays[2]);
                break;
            }
        }
        result = fov;
        return Status::Ok;
    }

    namespace detail
    {
        // Bound absolute displacements over |u| <= x, |v| <= y using the
        // triangle inequality. Fixed-direction polynomials use a scaled radius.
        PLACAMERA_BOUNDS_HD Point2 displacementBound(const Brown& d, double x, double y) noexcept
        {
            const bool fixed = d.field == Field::FixedDirection;
            const double u = fixed ? d.aspect*x : x;
            const double q = u*u + y*y;
            const double radial = q*(::fabs(d.k1) + q*(::fabs(d.k2) + q*::fabs(d.k3)));
            if (fixed)
            {
                const double offset = q*(::fabs(d.p1) + q*::fabs(d.p2));
                return {x*radial + ::fabs(d.offsetX)*offset, y*radial + ::fabs(d.offsetY)*offset};
            }
            const bool meta = d.field == Field::Metashape;
            const double dr = radial + ::fabs(d.k4)*q*q*q*q;
            const double scale = meta ? 1 + q*(::fabs(d.p3) + q*::fabs(d.p4)) : 1;
            const double px = ::fabs(meta ? d.p1 : d.p2), py = ::fabs(meta ? d.p2 : d.p1);
            return {x*dr + scale*(px*(q+2*x*x) + 2*py*x*y) + ::fabs(d.affineX)*x + ::fabs(d.affineY)*y,
                    y*dr + scale*(py*(q+2*y*y) + 2*px*x*y)};
        }
    }

    // Enclose all forward rays in slope coordinates (X/Z, Y/Z), including
    // the interior of the rectangle. No sampled inverse is used for culling.
    PLACAMERA_BOUNDS_HD Status normalizedRayBounds(const Lens& lens, PixelRect r, RayBounds& result) noexcept
    {
        if (!detail::validRect(r) || !detail::validRaster(lens) || !detail::validMapping(lens) ||
            !(lens.fx > 0 && lens.fy > 0) || !detail::finite(lens.fx) ||
            !detail::finite(lens.fy) || !detail::finite(lens.skew))
            return Status::InvalidArgument;
        if (lens.mapping == Mapping::IdealToObserved && hasDistortion(lens))
            return Status::OutsideDomain;

        // The pixel-to-observed map is affine. Its extrema lie at corners.
        RayBounds b{};
        for (int i = 0; i < 4; ++i)
        {
            const double v = (i & 2) ? r.bottom : r.top;
            const double u = (i & 1) ? r.right : r.left;
            const auto point = detail::observedPoint(lens, {u, v});
            const double x = point.x, y = point.y;
            if (!detail::finite(x) || !detail::finite(y))
                return Status::OutsideDomain;
            if (i == 0)
                b = {x, y, x, y};
            b.minX = ::fmin(b.minX, x);
            b.maxX = ::fmax(b.maxX, x);
            b.minY = ::fmin(b.minY, y);
            b.maxY = ::fmax(b.maxY, y);
        }

        const double x = ::fmax(::fabs(b.minX), ::fabs(b.maxX));
        const double y = ::fmax(::fabs(b.minY), ::fabs(b.maxY));
        const auto delta = detail::displacementBound(lens.brown, x, y);
        if (!detail::valid(delta))
            return Status::OutsideDomain;
        // Outward padding for rounding in the polynomial and ray conversion.
        const double dx = delta.x + 1e-13*(1+x+delta.x);
        const double dy = delta.y + 1e-13*(1+y+delta.y);
        b.minX -= dx; b.maxX += dx;
        b.minY -= dy; b.maxY += dy;
        if (lens.projection == Projection::Equidistant)
        {
            const double radius = ::hypot(x+dx, y+dy);
            if (!(radius < detail::pi/2 - 1e-7))
                return Status::OutsideDomain;
            // tan(theta)/theta increases from one on the forward hemisphere.
            const double scale = ::tan(radius)/radius;
            b.minX = ::fmin(b.minX, b.minX*scale);
            b.maxX = ::fmax(b.maxX, b.maxX*scale);
            b.minY = ::fmin(b.minY, b.minY*scale);
            b.maxY = ::fmax(b.maxY, b.maxY*scale);
        }
        if (!detail::finite(b.maxX-b.minX) || !detail::finite(b.maxY-b.minY))
            return Status::OutsideDomain;
        result = b;
        return Status::Ok;
    }

    // World-space unit normals through the eye, without near/far clipping.
    // On any failure the caller must retain all candidates for this frame.
    PLACAMERA_BOUNDS_HD Status cameraFrustum(const Frame& frame, PixelRect rect, Frustum& result) noexcept
    {
        if (!detail::valid(frame.center))
            return Status::InvalidArgument;
        RayBounds b{};
        const auto status = normalizedRayBounds(frame.lens, rect, b);
        if (status != Status::Ok)
            return status;

        const Vec3 local[] = {{b.minX,b.minY,1}, {b.maxX,b.minY,1},
                              {b.maxX,b.maxY,1}, {b.minX,b.maxY,1}};
        Vec3 corners[4]{};
        for (int i = 0; i < 4; ++i)
            if (cameraToWorldDirection(frame, local[i], corners[i]) != Status::Ok)
                return Status::OutsideDomain;
        Frustum view{};
        view.eye = frame.center;
        for (int i = 0; i < 4; ++i)
        {
            const auto n = detail::cross(corners[i], corners[(i+1)%4]);
            const double length = ::sqrt(detail::dot(n, n));
            const double side = detail::dot(n, corners[(i+2)%4]);
            if (!(length > 1e-12 && ::fabs(side) > 1e-12))
                return Status::OutsideDomain;
            const double scale = ::copysign(1.0/length, side);
            view.inward[i] = {scale*n.x, scale*n.y, scale*n.z};
        }
        result = view;
        return Status::Ok;
    }
}

#undef PLACAMERA_BOUNDS_HD
