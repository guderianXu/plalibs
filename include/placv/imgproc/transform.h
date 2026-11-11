#pragma once

#include <array>

namespace placv
{
    // Row-major source -> destination map: [x',y'] = [m00*x+m01*y+m02, m10*x+m11*y+m12].
    // Default construction is identity. compose(before) applies before, then this transform.
    // inverse/compose reject nonfinite inputs; inverse rejects singular/numerically singular
    // matrices. Unrepresentable results throw ResourceError. No image metadata is involved.
    struct AffineTransform
    {
        std::array<double, 6> coefficients{1, 0, 0, 0, 1, 0};
        static AffineTransform identity() noexcept;
        AffineTransform inverse() const;
        AffineTransform compose(const AffineTransform& before) const;
    };

    // Row-major homogeneous source -> destination 3x3 matrix, acting on column [x,y,1].
    // Divide the first two resulting coordinates by the third. Zero denominator is undefined.
    // Same identity, composition, validation and exception rules as AffineTransform.
    struct PerspectiveTransform
    {
        std::array<double, 9> coefficients{1, 0, 0, 0, 1, 0, 0, 0, 1};
        static PerspectiveTransform identity() noexcept;
        PerspectiveTransform inverse() const;
        PerspectiveTransform compose(const PerspectiveTransform& before) const;
    };
} // namespace placv
