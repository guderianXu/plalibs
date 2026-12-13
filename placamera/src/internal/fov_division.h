#pragma once

#include "placamera/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>

namespace placamera::internal
{
    inline std::array<double, 2> invalidProjectionPoint() noexcept
    {
        constexpr double nan = std::numeric_limits<double>::quiet_NaN();
        return {nan, nan};
    }

    inline std::array<double, 2> projectDivision(double k, const Vector3& ray) noexcept
    {
        const auto [x, y, depth] = ray;
        const double radius = std::hypot(x, y);
        if (k == 0.0 || radius == 0.0)
        {
            return depth > 0.0 ? std::array<double, 2>{x / depth, y / depth} : invalidProjectionPoint();
        }

        const double root = 2.0 * std::sqrt(std::abs(k)) * radius;
        double distorted_radius = 0.0;
        if (k > 0.0)
        {
            constexpr double RelativeTolerance = 8.0 * std::numeric_limits<double>::epsilon();
            if (depth <= 0.0 || root > depth * (1.0 + RelativeTolerance))
            {
                return invalidProjectionPoint();
            }
            const double discriminant = std::max(0.0, depth - root) * (depth + root);
            distorted_radius = (2.0 * radius) / (depth + std::sqrt(discriminant));
        }
        else
        {
            const double discriminant = std::hypot(depth, root);
            // Rationalize the denominator for back-facing rays near the optical axis.
            distorted_radius = depth >= 0.0 ? (2.0 * radius) / (depth + discriminant)
                                             : (discriminant - depth) / (std::sqrt(-k) * root);
        }
        return {(x / radius) * distorted_radius, (y / radius) * distorted_radius};
    }

    inline double fovSlope(double omega) noexcept
    {
        // The exact limit prevents underflow in omega / 2 for subnormal coefficients.
        return omega < 1.0e-8 ? 1.0 : 2.0 * std::tan(omega * 0.5) / omega;
    }

    inline std::array<double, 2> projectFov(double omega, const Vector3& ray) noexcept
    {
        const auto [x, y, depth] = ray;
        if (depth <= 0.0)
        {
            return invalidProjectionPoint();
        }
        omega = std::abs(omega);
        const double radius = std::hypot(x, y);
        const double slope = fovSlope(omega);
        const double argument = (omega * slope) * radius;
        if (omega == 0.0 || argument < 1.0e-8 * depth || radius == 0.0)
        {
            return {(x / depth) * slope, (y / depth) * slope};
        }
        const double distorted_radius = std::atan2(argument, depth) / omega;
        return {(x / radius) * distorted_radius, (y / radius) * distorted_radius};
    }

    inline std::optional<Vector3> liftFov(double omega, const std::array<double, 2>& point) noexcept
    {
        const auto [x, y] = point;
        omega = std::abs(omega);
        if (omega == 0.0)
        {
            return Vector3{x, y, 1.0};
        }
        const double angle = omega * std::hypot(x, y);
        if (angle >= std::numbers::pi / 2.0)
        {
            return std::nullopt;
        }
        const double factor = (angle > 0.0 ? std::tan(angle) / angle : 1.0) / fovSlope(omega);
        return Vector3{x * factor, y * factor, 1.0};
    }

    inline std::optional<Vector3> liftDivision(double k, const std::array<double, 2>& point) noexcept
    {
        double radial_squared = 0.0;
        if (k != 0.0)
        {
            const double radius = std::sqrt(std::abs(k)) * std::hypot(point[0], point[1]);
            constexpr double RelativeTolerance = 8.0 * std::numeric_limits<double>::epsilon();
            if (k > 0.0 && radius > 1.0 + RelativeTolerance)
            {
                return std::nullopt;
            }
            radial_squared = std::copysign(radius * radius, k);
        }
        return Vector3{point[0], point[1], 1.0 + radial_squared};
    }
} // namespace placamera::internal
