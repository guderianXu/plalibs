#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <optional>

namespace placamera::internal
{
    inline double radialPolynomial(const double* coefficients, std::size_t count, double radiusSquared) noexcept
    {
        double value = coefficients[count - 1];
        while (count > 1)
        {
            value = value * radiusSquared + coefficients[count - 2];
            --count;
        }
        return 1.0 + value * radiusSquared;
    }

    namespace radial_detail
    {
        // Solve inside a bracket whose endpoints have opposite signs.
        double bracketedZero(const auto& evaluate, double lower, double upper, double at_lower) noexcept
        {
            for (int iteration = 0; iteration < 80; ++iteration)
            {
                const double middle = std::midpoint(lower, upper);
                if (middle == lower || middle == upper)
                {
                    return middle;
                }
                const double at_middle = evaluate(middle);
                if (at_middle == 0.0)
                {
                    return middle;
                }
                if (std::signbit(at_middle) == std::signbit(at_lower))
                {
                    lower = middle;
                }
                else
                {
                    upper = middle;
                }
            }
            return std::midpoint(lower, upper);
        }

        using Polynomial = std::array<double, 5>;

        struct PolynomialZeros
        {
            std::array<double, 4> values{};
            std::size_t count = 0;
        };

        inline PolynomialZeros polynomialZeros(const Polynomial& coefficients, std::size_t degree, double upper) noexcept
        {
            while (degree > 0 && coefficients[degree] == 0.0)
            {
                --degree;
            }
            if (degree == 0)
            {
                return {};
            }
            Polynomial derivative{};
            for (std::size_t power = 1; power <= degree; ++power)
            {
                derivative[power - 1] = static_cast<double>(power) * coefficients[power];
            }
            const auto extrema = polynomialZeros(derivative, degree - 1, upper);
            const auto evaluate = [&](double value)
            {
                double result = coefficients[degree];
                for (std::size_t power = degree; power > 0; --power)
                {
                    result = std::fma(result, value, coefficients[power - 1]);
                }
                return result;
            };
            PolynomialZeros roots;
            double left = 0.0;
            double at_left = coefficients[0];
            // Each interval between derivative roots is monotone and has at most one root.
            for (std::size_t interval = 0; interval <= extrema.count; ++interval)
            {
                const double right = interval < extrema.count ? extrema.values[interval] : upper;
                const double at_right = evaluate(right);
                if (at_right == 0.0 && right > left)
                {
                    roots.values[roots.count++] = right;
                }
                else if (at_left != 0.0 && at_right != 0.0 && std::signbit(at_left) != std::signbit(at_right))
                {
                    roots.values[roots.count++] = bracketedZero(evaluate, left, right, at_left);
                }
                left = right;
                at_left = at_right;
            }
            return roots;
        }
    } // namespace radial_detail

    /** End of the principal branch for a radial model with up to four coefficients. */
    inline double radialBranchLimit(const double* coefficients, std::size_t count, double maximum_radius) noexcept
    {
        double scale = 1.0;
        for (std::size_t order = 0; order < count; ++order)
        {
            scale = std::max(scale, std::abs(coefficients[order]));
        }
        radial_detail::Polynomial derivative{1.0 / scale};
        for (std::size_t order = 0; order < count; ++order)
        {
            derivative[order + 1] = static_cast<double>(2 * order + 3) * (coefficients[order] / scale);
        }
        const auto turning_points = radial_detail::polynomialZeros(derivative, count, maximum_radius * maximum_radius);
        return turning_points.count > 0 ? std::sqrt(turning_points.values[0]) : maximum_radius;
    }

    /** Invert r * P(r^2) on the increasing interval [0, upper] returned by radialBranchLimit. */
    inline std::optional<double>
    invertRadialOnBranch(const double* coefficients, std::size_t count, double radius, double upper) noexcept
    {
        if (!std::isfinite(radius) || radius < 0.0)
        {
            return std::nullopt;
        }
        if (radius == 0.0)
        {
            return 0.0;
        }
        const auto residual = [&](double value)
        { return value * radialPolynomial(coefficients, count, value * value) - radius; };
        const double at_upper = residual(upper);
        if (std::isnan(at_upper) || at_upper < 0.0)
        {
            return std::nullopt;
        }
        if (at_upper == 0.0)
        {
            return upper;
        }

        double lower = 0.0;
        double value = radius < upper ? radius : 0.5 * upper;
        for (int iteration = 0; iteration < 12; ++iteration)
        {
            // Horner evaluation of P and its derivative at s = r^2.
            const double s = value * value;
            double polynomial = coefficients[count - 1];
            double derivative = 0.0;
            for (std::size_t i = count - 1; i > 0; --i)
            {
                derivative = derivative * s + polynomial;
                polynomial = polynomial * s + coefficients[i - 1];
            }
            derivative = derivative * s + polynomial;
            polynomial = polynomial * s + 1.0;
            const double error = value * polynomial - radius;
            if (error == 0.0)
            {
                return value;
            }
            if (error < 0.0)
            {
                lower = value;
            }
            else
            {
                upper = value;
            }

            const double slope = polynomial + 2.0 * s * derivative;
            if (!(slope > 0.0) || !std::isfinite(slope))
            {
                break;
            }
            const double next = value - error / slope;
            if (next == value)
            {
                return value;
            }
            value = next > lower && next < upper ? next : std::midpoint(lower, upper);
        }
        // Near a stationary point a tiny residual can still hide a large angular error.
        return radial_detail::bracketedZero(residual, lower, upper, -radius);
    }
} // namespace placamera::internal
