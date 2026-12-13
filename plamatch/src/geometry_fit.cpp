#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "geometry_fit.h"

namespace plamatch::geometry_detail
{
    namespace
    {
        Matrix multiply(const Matrix& a, const Matrix& b)
        {
            Matrix product{};
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    for (int k = 0; k < 3; ++k)
                        product[3*i+j] += a[3*i+k] * b[3*k+j];
            return product;
        }

        Matrix transpose(const Matrix& m)
        {
            return {m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]};
        }

        // Cyclic Jacobi on the normalized 9x9 DLT normal matrix or 3x3 Gram matrix.
        // The columns of vectors are the eigenvectors, ordered through the permutation.
        template <std::size_t N>
        struct Eigen
        {
            std::array<double, N*N> vectors{};
            std::array<std::size_t, N> order{};
            std::array<double, N> values{};

            explicit Eigen(std::array<double, N*N> a)
            {
                for (std::size_t i = 0; i < N; ++i)
                    vectors[i*N+i] = 1;
                for (int sweep = 0; sweep < 64; ++sweep)
                {
                    bool changed = false;
                    for (std::size_t p = 0; p < N; ++p)
                        for (std::size_t q = p + 1; q < N; ++q)
                        {
                            const double d = a[p*N+q], x = a[p*N+p], y = a[q*N+q];
                            if (std::abs(d) <= 1e-15 * (std::abs(x) + std::abs(y)))
                                continue;
                            changed = true;
                            const double tau = (y - x) / (2*d);
                            const double t = std::copysign(1.0, tau) / (std::abs(tau) + std::hypot(1.0, tau));
                            const double c = 1 / std::sqrt(1 + t*t), s = t*c;
                            for (std::size_t k = 0; k < N; ++k)
                            {
                                const auto rotate = [c, s](double& u, double& v)
                                {
                                    const double temp = c*u - s*v;
                                    v = s*u + c*v;
                                    u = temp;
                                };
                                rotate(vectors[k*N+p], vectors[k*N+q]);
                                if (k != p && k != q)
                                {
                                    rotate(a[k*N+p], a[k*N+q]);
                                    a[p*N+k] = a[k*N+p];
                                    a[q*N+k] = a[k*N+q];
                                }
                            }
                            a[p*N+p] = x - t*d;
                            a[q*N+q] = y + t*d;
                            a[p*N+q] = a[q*N+p] = 0;
                        }
                    if (!changed)
                        break;
                }
                for (std::size_t i = 0; i < N; ++i)
                    values[i] = a[i*N+i];
                std::iota(order.begin(), order.end(), 0);
                std::sort(order.begin(), order.end(), [&](auto i, auto j) { return values[i] < values[j]; });
            }
        };

        bool constrainEpipolar(Matrix& m, bool essential)
        {
            const Eigen<3> eig(multiply(transpose(m), m));
            const auto& v = eig.vectors;
            const auto& order = eig.order;
            if (!(eig.values[order[1]] > 1e-14 * eig.values[order[2]]))
                return false;
            // Keep the two dominant singular directions. E also requires equal singular values.
            Matrix projection{};
            for (int k = 1; k <= 2; ++k)
            {
                const auto col = order[k];
                const double weight = essential ? 1 / std::sqrt(eig.values[col]) : 1;
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j)
                        projection[3*i+j] += weight * v[3*i+col] * v[3*j+col];
            }
            m = multiply(m, projection);
            return true;
        }

        Matrix inverseCalibration(const CameraIntrinsics& k)
        {
            return {1/k.fx, 0, -k.cx/k.fx, 0, 1/k.fy, -k.cy/k.fy, 0, 0, 1};
        }

        struct Normalization
        {
            double x = 0, y = 0, scale = 0;

            Matrix forward() const { return {scale, 0, -scale*x, 0, scale, -scale*y, 0, 0, 1}; }
            Matrix inverse() const { return {1/scale, 0, x, 0, 1/scale, y, 0, 0, 1}; }
        };

        Normalization normalize(std::span<const Pair> points, std::span<const std::size_t> sample, Point Pair::*side)
        {
            Normalization n;
            for (auto i : sample)
            {
                n.x += (points[i].*side).x;
                n.y += (points[i].*side).y;
            }
            n.x /= sample.size();
            n.y /= sample.size();
            double spread = 0;
            for (auto i : sample)
            {
                const auto& p = points[i].*side;
                spread += std::hypot(p.x - n.x, p.y - n.y);
            }
            if (spread > 0)
                n.scale = std::sqrt(2.0) * sample.size() / spread;
            return n;
        }
    }

    std::optional<Model> fit(std::span<const Pair> points, std::span<const std::size_t> sample,
                             const GeometryOptions& options)
    {
        const auto a = normalize(points, sample, &Pair::a), b = normalize(points, sample, &Pair::b);
        if (!(a.scale > 0 && b.scale > 0 && std::isfinite(a.scale) && std::isfinite(b.scale)))
            return {};
        const bool homography = options.model == GeometryModel::Homography;
        std::array<double, 81> normal{};
        const auto accumulate = [&](const Matrix& row)
        {
            for (int i = 0; i < 9; ++i)
                for (int j = 0; j < 9; ++j)
                    normal[i*9+j] += row[i] * row[j];
        };
        for (auto i : sample)
        {
            const auto& p = points[i];
            const double x = (p.a.x - a.x)*a.scale, y = (p.a.y - a.y)*a.scale;
            const double u = (p.b.x - b.x)*b.scale, v = (p.b.y - b.y)*b.scale;
            if (homography)
            {
                accumulate({x, y, 1, 0, 0, 0, -u*x, -u*y, -u});
                accumulate({0, 0, 0, x, y, 1, -v*x, -v*y, -v});
            }
            else
                accumulate({u*x, u*y, u, v*x, v*y, v, x, y, 1});
        }
        const Eigen<9> eig(normal);
        if (!(eig.values[eig.order[1]] > 1e-12 * eig.values[eig.order[8]]))
            return {}; // More than one null direction: insufficient independent constraints.
        Matrix m{};
        for (int i = 0; i < 9; ++i)
            m[i] = eig.vectors[9*i+eig.order[0]];
        Matrix pixel{};
        if (homography)
        {
            const double det = m[0]*(m[4]*m[8]-m[5]*m[7]) - m[1]*(m[3]*m[8]-m[5]*m[6])
                             + m[2]*(m[3]*m[7]-m[4]*m[6]);
            if (std::abs(det) < 1e-10)
                return {};
            m = multiply(b.inverse(), multiply(m, a.forward()));
            pixel = m;
        }
        else
        {
            const bool essential = options.model == GeometryModel::Essential;
            if (!essential && !constrainEpipolar(m, false))
                return {};
            m = multiply(transpose(b.forward()), multiply(m, a.forward()));
            if (essential)
            {
                const auto& k1 = *options.firstCamera;
                const auto& k2 = *options.secondCamera;
                const Matrix left{k1.fx, 0, k1.cx, 0, k1.fy, k1.cy, 0, 0, 1};
                const Matrix right{k2.fx, 0, k2.cx, 0, k2.fy, k2.cy, 0, 0, 1};
                m = multiply(transpose(right), multiply(m, left));
                if (!constrainEpipolar(m, true))
                    return {};
                pixel = multiply(transpose(inverseCalibration(k2)), multiply(m, inverseCalibration(k1)));
            }
            else
                pixel = m;
        }
        for (int i = 0; i < 9; ++i)
            if (!std::isfinite(m[i]) || !std::isfinite(pixel[i]))
                return {};
        return Model{m, pixel};
    }

    double squaredError(const Matrix& m, const Pair& p, GeometryModel model)
    {
        const auto [x, y] = p.a;
        const auto [u, v] = p.b;
        const double a = m[0]*x + m[1]*y + m[2];
        const double b = m[3]*x + m[4]*y + m[5];
        const double c = m[6]*x + m[7]*y + m[8];
        constexpr double infinity = std::numeric_limits<double>::infinity();
        if (model == GeometryModel::Homography)
        {
            if (c == 0)
                return infinity;
            const double dx = a/c - u, dy = b/c - v;
            return dx*dx + dy*dy;
        }
        const double d = m[0]*u + m[3]*v + m[6], e = m[1]*u + m[4]*v + m[7];
        const double residual = u*a + v*b + c;
        const double denominator = a*a + b*b + d*d + e*e;
        return denominator > 0 ? residual*residual / denominator : infinity;
    }
} // namespace plamatch::geometry_detail
