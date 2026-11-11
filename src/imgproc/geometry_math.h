#pragma once

#include <algorithm>
#include <cmath>

#include "placv/imgproc/geometry.h"

namespace placv::detail
{
    inline void validateWarp(Interpolation interpolation, BorderMode border)
    {
        if (interpolation != Interpolation::Nearest && interpolation != Interpolation::Linear)
        {
            throw ArgumentError("Unknown geometric interpolation");
        }
        if (border != BorderMode::Replicate && border != BorderMode::Reflect101 && border != BorderMode::Constant)
        {
            throw ArgumentError("Unknown geometric border mode");
        }
    }
    struct InverseParts
    {
        std::array<double, 9> adjugate;
        double determinant;
        double scale;
    };
    inline InverseParts inverseParts(const PerspectiveTransform& transform)
    {
        double scale = 0;
        for (const double value : transform.coefficients)
        {
            if (!std::isfinite(value))
            {
                throw ArgumentError("Transform coefficients must be finite");
            }
            scale = std::max(scale, std::abs(value));
        }
        if (scale == 0)
        {
            throw ArgumentError("Transform is singular");
        }
        std::array<double, 9> m;
        for (std::size_t i = 0; i < 9; ++i)
        {
            m[i] = transform.coefficients[i] / scale;
        }
        const std::array<double, 9> adjugate{m[4] * m[8] - m[5] * m[7],
                                             m[2] * m[7] - m[1] * m[8],
                                             m[1] * m[5] - m[2] * m[4],
                                             m[5] * m[6] - m[3] * m[8],
                                             m[0] * m[8] - m[2] * m[6],
                                             m[2] * m[3] - m[0] * m[5],
                                             m[3] * m[7] - m[4] * m[6],
                                             m[1] * m[6] - m[0] * m[7],
                                             m[0] * m[4] - m[1] * m[3]};
        const double determinant = m[0] * adjugate[0] + m[1] * adjugate[3] + m[2] * adjugate[6];
        if (determinant == 0 || !std::isfinite(determinant))
        {
            throw ArgumentError("Transform is singular or not numerically invertible");
        }
        // Homogeneous sampling cancels the determinant, avoiding a potentially overflowing division.
        return {adjugate, determinant, scale};
    }
    inline std::array<double, 9> inverseTransform(const PerspectiveTransform& transform)
    {
        return inverseParts(transform).adjugate;
    }
    inline PerspectiveTransform projective(const AffineTransform& transform)
    {
        const std::array<double, 6>& m = transform.coefficients;
        return {{m[0], m[1], m[2], m[3], m[4], m[5], 0, 0, 1}};
    }
} // namespace placv::detail
