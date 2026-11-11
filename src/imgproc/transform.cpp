#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "geometry_math.h"

namespace placv
{
    namespace
    {
        template <std::size_t N> void finite(const std::array<double, N>& coefficients)
        {
            for (const double value : coefficients)
            {
                if (!std::isfinite(value))
                {
                    throw ArgumentError("Transform coefficients must be finite");
                }
            }
        }

        double representable(double value)
        {
            if (!std::isfinite(value))
            {
                throw ResourceError("Transform result is not representable as finite double");
            }
            return value;
        }

        // numerator/(determinant*scale), without an overflowing intermediate product/division.
        double inverseCoefficient(double numerator, double determinant, double scale)
        {
            int numerator_exponent = 0, determinant_exponent = 0, scale_exponent = 0;
            const double numerator_fraction = std::frexp(numerator, &numerator_exponent);
            const double determinant_fraction = std::frexp(determinant, &determinant_exponent);
            const double scale_fraction = std::frexp(scale, &scale_exponent);
            const double value = representable(std::scalbn(numerator_fraction / (determinant_fraction * scale_fraction),
                                                           numerator_exponent - determinant_exponent - scale_exponent));
            if (value == 0 && numerator != 0)
            {
                throw ResourceError("Transform inverse coefficient underflows double precision");
            }
            return value;
        }
    } // namespace

    AffineTransform AffineTransform::identity() noexcept
    {
        return {};
    }

    AffineTransform AffineTransform::inverse() const
    {
        finite(coefficients);
        const std::array<double, 6>& m = coefficients;
        // Translation does not determine conditioning of the 2x2 linear part.
        const double scale = std::max({std::abs(m[0]), std::abs(m[1]), std::abs(m[3]), std::abs(m[4])});
        if (scale == 0)
        {
            throw ArgumentError("Affine transform is singular");
        }
        const double a = m[0] / scale, b = m[1] / scale, c = m[3] / scale, d = m[4] / scale;
        const double determinant = a * d - b * c;
        if (determinant == 0 || !std::isfinite(determinant))
        {
            throw ArgumentError("Affine transform is singular or not numerically invertible");
        }
        AffineTransform result;
        std::array<double, 6>& output = result.coefficients;
        output[0] = inverseCoefficient(d, determinant, scale);
        output[1] = inverseCoefficient(-b, determinant, scale);
        output[3] = inverseCoefficient(-c, determinant, scale);
        output[4] = inverseCoefficient(a, determinant, scale);
        output[2] = representable(std::fma(-output[0], m[2], -output[1] * m[5]));
        output[5] = representable(std::fma(-output[3], m[2], -output[4] * m[5]));
        return result;
    }

    AffineTransform AffineTransform::compose(const AffineTransform& before) const
    {
        finite(coefficients);
        finite(before.coefficients);
        const std::array<double, 6>& a = coefficients;
        const std::array<double, 6>& b = before.coefficients;
        AffineTransform result;
        for (std::size_t row = 0; row < 2; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                const double translation = column == 2 ? a[row * 3 + 2] : 0;
                result.coefficients[row * 3 + column] = representable(
                    std::fma(a[row * 3], b[column], std::fma(a[row * 3 + 1], b[3 + column], translation)));
            }
        }
        return result;
    }

    PerspectiveTransform PerspectiveTransform::identity() noexcept
    {
        return {};
    }

    PerspectiveTransform PerspectiveTransform::inverse() const
    {
        const detail::InverseParts parts = detail::inverseParts(*this);
        PerspectiveTransform result;
        for (std::size_t i = 0; i < 9; ++i)
        {
            result.coefficients[i] = inverseCoefficient(parts.adjugate[i], parts.determinant, parts.scale);
        }
        return result;
    }

    PerspectiveTransform PerspectiveTransform::compose(const PerspectiveTransform& before) const
    {
        finite(coefficients);
        finite(before.coefficients);
        PerspectiveTransform result;
        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                double value = 0;
                for (std::size_t i = 0; i < 3; ++i)
                {
                    value = std::fma(coefficients[row * 3 + i], before.coefficients[i * 3 + column], value);
                }
                result.coefficients[row * 3 + column] = representable(value);
            }
        }
        return result;
    }
} // namespace placv
