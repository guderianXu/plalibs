#pragma once

#include <array>
#include <optional>

namespace placamera
{

    /** Lower triangular factor of the measured world-to-camera axes, after removing
     * the proper rotation stored in Pose. Packed as L00, L10, L11, L20, L21, L22.
     */
    struct FrameAxisCorrection
    {
        std::array<double, 6> lower{1, 0, 1, 0, 0, 1};

        std::array<double, 3> apply(const std::array<double, 3>& v) const noexcept
        {
            const auto& [a, b, c, d, e, f] = lower;
            return {a*v[0], b*v[0] + c*v[1], d*v[0] + e*v[1] + f*v[2]};
        }

        std::array<double, 3> solve(const std::array<double, 3>& v) const noexcept
        {
            const auto& [a, b, c, d, e, f] = lower;
            const double x = v[0] / a;
            const double y = (v[1] - b*x) / c;
            return {x, y, (v[2] - d*x - e*y) / f};
        }

        bool operator==(const FrameAxisCorrection&) const = default;
    };

    /** Direction of the normalized Brown polynomial, including its input affine terms. */
    enum class DistortionDirection
    {
        IdealToObserved,
        ObservedToIdeal,
    };

    /** Fixed-direction decentering on a right/down pinhole image plane.
     * With q = (aspect*x)^2 + y^2, the normalized displacement is
     * (p1*q + p2*q^2) * (-sin(phi)/aspect, cos(phi)). The fixed aspect
     * is the calibrated fu/fv, independent of later raster resampling.
     */
    struct FixedDirectionDecentering
    {
        double phiRadians = 0.0;
        double aspect = 1.0;

        bool operator==(const FixedDirectionDecentering&) const = default;
    };

    /**
     * Exact decomposition of an absolute principal point.
     *
     * imageCenter and the calibrated offsets are retained independently so an
     * inverse projection never has to recover the centre by subtracting two
     * rounded floating-point values. cx/cy in MetashapeCalibration remain the
     * active absolute principal point.
     */
    struct PrincipalPointDecomposition
    {
        double imageCenterX = 0.0;
        double imageCenterY = 0.0;
        double cxOffset = 0.0;
        double cyOffset = 0.0;

        bool operator==(const PrincipalPointDecomposition&) const = default;
    };

    /**
     * Lossless Metashape-compatible pixel calibration.
     *
     * Pixels are formed as `(f + b1) * x + b2 * y + cx` and
     * `f * y + cy`. Radial distortion uses k1..k4. p1/p2 form the
     * Metashape tangential field and p3/p4 scale the complete field by
     * `1 + p3*r^2 + p4*r^4`.
     */
    struct MetashapeCalibration
    {
        double f = 0.0;
        double cx = 0.0;
        double cy = 0.0;
        double b1 = 0.0;
        double b2 = 0.0;
        double k1 = 0.0;
        double k2 = 0.0;
        double k3 = 0.0;
        double k4 = 0.0;
        double p1 = 0.0;
        double p2 = 0.0;
        double p3 = 0.0;
        double p4 = 0.0;
        std::optional<PrincipalPointDecomposition> principalPointDecomposition;

        // PlaCamera extensions. These act on the polynomial input, independently of b1/b2.
        DistortionDirection direction = DistortionDirection::IdealToObserved;
        double affineX = 0.0;
        double affineY = 0.0;
        FrameAxisCorrection axes;
        std::optional<FixedDirectionDecentering> fixedDirection;

        bool operator==(const MetashapeCalibration&) const = default;
    };

    /** Original frame-specific spelling retained for source compatibility. */
    using FrameCalibration = MetashapeCalibration;

} // namespace placamera
