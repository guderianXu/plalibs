#pragma once

#include "plamatch/geometry.h"

namespace plamatch::geometry_detail
{
    using Matrix = std::array<double, 9>;
    struct Point { double x, y; };
    struct Pair { Point a, b; };
    struct Model
    {
        Matrix matrix;
        Matrix pixelMatrix;
    };

    std::optional<Model> fit(std::span<const Pair> points, std::span<const std::size_t> sample,
                             const GeometryOptions& options);
    double squaredError(const Matrix& pixelMatrix, const Pair& pair, GeometryModel model);
}
