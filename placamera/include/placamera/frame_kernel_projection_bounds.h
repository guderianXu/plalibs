#pragma once

#include <placamera/frame_kernel.h>

#if defined(__CUDACC__)
#define PLACAMERA_SCALE_HD __host__ __device__ inline
#else
#define PLACAMERA_SCALE_HD inline
#endif

namespace placamera::kernel
{
    struct SpatialBounds { Vec3 minimum, maximum; };

    // For the stored normalized-plane mapping p -> p + D(p), bound the
    // Euclidean norm of D and the spectral norm of its derivative on a disk.
    struct DistortionBound { double displacement, derivative; };
    struct ProjectionScaleBound
    {
        double pixelsPerWorldUnit;
        double inverseErrorPixels; // Combined residual allowance for two projections.
        double minimumDepth;
    };

    PLACAMERA_SCALE_HD Status distortionDerivativeBound(const Brown& d, double radius,
                                                        DistortionBound& result) noexcept
    {
        if (!(radius >= 0) || !detail::finite(radius))
            return Status::InvalidArgument;
        const bool fixed = d.field == Field::FixedDirection;
        if ((!fixed && d.field != Field::Metashape && d.field != Field::OpenCv) ||
            (fixed && (!(d.aspect > 0) || !detail::finite(d.aspect))))
            return Status::InvalidArgument;

        // q = |A p|^2, ||A|| = max(1,aspect) for a fixed direction.
        // A homogeneous term of degree n with multilinear norm c contributes
        // c*r^n to displacement and n*c*r^(n-1) to the derivative.
        const double aspect = fixed ? ::fmax(1., d.aspect) : 1.;
        const double scaled = aspect*radius;
        const double q = scaled*scaled;
        const double a = q*::fabs(d.k1), b = q*q*::fabs(d.k2), c = q*q*q*::fabs(d.k3);
        const double e = fixed ? 0 : q*q*q*q*::fabs(d.k4);
        double relative = a+b+c+e;
        double norm = 3*a+5*b+7*c+9*e;
        if (fixed)
        {
            // offset*(p1*q+p2*q^2) is a vector in a fixed direction, not
            // the quadratic tangential field of the other Brown conventions.
            const double s = ::hypot(d.offsetX,d.offsetY)*aspect*scaled;
            const double t = s*::fabs(d.p1), u = s*q*::fabs(d.p2);
            relative += t+u;
            norm += 2*t+4*u;
        }
        else
        {
            // The tangential term is v*|p|^2 + 2*p*(v.p), ||v|| = hypot(p1,p2).
            const double t = 3*radius*::hypot(d.p1,d.p2);
            const double u = d.field == Field::Metashape ? t*q*::fabs(d.p3) : 0;
            const double v = d.field == Field::Metashape ? t*q*q*::fabs(d.p4) : 0;
            const double affine = ::hypot(d.affineX,d.affineY);
            relative += t+u+v+affine;
            norm += 2*t+4*u+6*v+affine;
        }
        const double displacement = radius*relative;
        if (!detail::finite(displacement) || !detail::finite(norm))
            return Status::OutsideDomain;
        result = {displacement, norm};
        return Status::Ok;
    }

    namespace detail
    {
        // sqrt(||M^T M||_infinity) bounds ||M||_2 even for measured,
        // non-orthogonal axes. M maps world vectors into camera coordinates.
        PLACAMERA_SCALE_HD double linearNormBound(const double* m) noexcept
        {
            double maximum = 0;
            for (int i = 0; i < 3; ++i)
            {
                double sum = 0;
                for (int j = 0; j < 3; ++j)
                    sum += ::fabs(m[i]*m[j] + m[i+3]*m[j+3] + m[i+6]*m[j+6]);
                if (!finite(sum))
                    return 0;
                maximum = ::fmax(maximum,sum);
            }
            return ::sqrt(maximum);
        }

        // Enclose the inverse branch connected to the origin. For |y| <= r,
        // p -> y-D(p) maps the closed disk of radius R into itself and is a
        // contraction if r+max|D| < R and max||D'|| = b < 1. Then the inverse
        // is Lipschitz with constant 1/(1-b). Trial radii do not sample D.
        PLACAMERA_SCALE_HD Status inverseScale(const Lens& lens, double r, double& scale) noexcept
        {
            const double factors[] = {1.05, 1.125, 1.25, 1.5};
            for (double factor : factors)
            {
                const double limit = factor*r + 1e-8;
                DistortionBound d{};
                if (distortionDerivativeBound(lens.brown, limit, d) != Status::Ok)
                    return Status::OutsideDomain;
                if (d.derivative < 1 - 1e-13 && r + d.displacement + 1e-9 < limit)
                {
                    scale = 1/(1-d.derivative);
                    return Status::Ok;
                }
            }
            return Status::OutsideDomain;
        }
    }

    // Structural eligibility only. A bound still needs a valid forward box
    // and proof of invertibility over its whole normalized footprint.
    PLACAMERA_SCALE_HD bool supportsProjectionScaleBound(const Lens& lens) noexcept
    {
        if (!detail::validMapping(lens) || !detail::validRaster(lens) || lens.skew != 0 ||
            !(lens.fx > 0 && lens.fy > 0) || !detail::finite(lens.fx) || !detail::finite(lens.fy))
            return false;
        if (!hasDistortion(lens))
            return true;
        const auto& d = lens.brown;
        return lens.mapping == Mapping::ObservedToIdeal &&
               (d.field == Field::FixedDirection ||
                (d.field == Field::Metashape && !d.k4 && !d.p3 && !d.p4));
    }

    // A world-space axis-aligned box, expanded by padding along every axis.
    // Output is assigned only on success. A failed proof must never be used
    // as a zero scale. Use the same options for projection and this bound.
    PLACAMERA_SCALE_HD Status projectionScaleBound(const Frame& frame, SpatialBounds box, double padding,
                                                   ProjectionScaleBound& result, Options options = {}) noexcept
    {
        const auto lo = box.minimum, hi = box.maximum;
        const auto& lens = frame.lens;
        if (!detail::valid(lo) || !detail::valid(hi) || lo.x > hi.x || lo.y > hi.y || lo.z > hi.z ||
            !(padding >= 0) || !detail::finite(padding) || !detail::valid(frame.center) ||
            !(options.tolerancePixels > 0) || !detail::finite(options.tolerancePixels) ||
            options.maximumIterations < 1 || !detail::validMapping(lens) || !detail::validRaster(lens) ||
            !(lens.fx > 0 && lens.fy > 0) || !detail::finite(lens.fx) || !detail::finite(lens.fy) ||
            !detail::finite(lens.skew))
            return Status::InvalidArgument;
        if (!supportsProjectionScaleBound(lens))
            return Status::OutsideDomain;

        // Depth is affine and transverse norm is convex, so the eight corners
        // suffice for a lower depth and an upper transverse radius.
        double z = 0, rho = 0;
        for (int i = 0; i < 8; ++i)
        {
            const Vec3 corner{(i & 1) ? hi.x+padding : lo.x-padding,
                              (i & 2) ? hi.y+padding : lo.y-padding,
                              (i & 4) ? hi.z+padding : lo.z-padding};
            Vec3 p{};
            if (worldToCameraPoint(frame, corner, p) != Status::Ok || !(p.z > 0))
                return Status::OutsideDomain;
            z = i == 0 ? p.z : ::fmin(z,p.z);
            rho = ::fmax(rho,::hypot(p.x,p.y));
        }
        const double focal = ::fmax(lens.fx,lens.fy);
        const double slope = rho/z;
        // Perspective has norm hypot(1,rho/z)/z. Both radial and tangential
        // scales of atan(r) on the forward hemisphere are at most one.
        double scale = detail::linearNormBound(frame.worldToCamera)*focal*::hypot(1.,slope)/z;
        double error = 0;
        if (hasDistortion(lens))
        {
            const double r = lens.projection == Projection::Equidistant ? ::atan(slope) : slope;
            double inverse = 0;
            const auto status = detail::inverseScale(lens, r, inverse);
            if (status != Status::Ok)
                return status;
            scale *= inverse;
            // Newton tests each coordinate separately in pixel units. Convert
            // both endpoint residuals to a Euclidean bound for unequal pitches.
            error = 2*options.tolerancePixels*::hypot(focal/lens.fx,focal/lens.fy)*inverse;
        }
        if (!(scale > 0) || !detail::finite(scale) || !detail::finite(error))
            return Status::OutsideDomain;
        result = {scale, error, z};
        return Status::Ok;
    }

    // Both endpoints and their connecting segment must lie in the bounded box.
    PLACAMERA_SCALE_HD Status projectionErrorBound(const ProjectionScaleBound& scale, double worldError,
                                                   double& pixels) noexcept
    {
        if (!(scale.pixelsPerWorldUnit > 0 && scale.minimumDepth > 0 && scale.inverseErrorPixels >= 0) ||
            !(worldError >= 0) || !detail::finite(worldError) || !detail::finite(scale.minimumDepth) ||
            !detail::finite(scale.pixelsPerWorldUnit) || !detail::finite(scale.inverseErrorPixels))
            return Status::InvalidArgument;
        const double value = worldError*scale.pixelsPerWorldUnit + scale.inverseErrorPixels;
        if (!detail::finite(value))
            return Status::OutsideDomain;
        pixels = value;
        return Status::Ok;
    }
}

#undef PLACAMERA_SCALE_HD
