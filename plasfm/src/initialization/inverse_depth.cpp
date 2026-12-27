#include "inverse_depth.hpp"

#include <plamatrix/dense/cholesky_lu.h>
#include <plamatrix/dense/svd.h>
#include <plamatrix/geometry/rotation.h>

#include <cmath>
#include <limits>
#include <numbers>
#include <vector>

namespace plasfm::initialization::detail
{
namespace
{
template <int R, int C>
using Mat = plamatrix::Matrix<double, R, C>;
using V3 = plamatrix::Vector3d;
using M3 = plamatrix::Matrix3d;
using Intrinsic = placamera::FrameIntrinsics;

V3 vector(const placamera::Vector3& v)
{
    return V3(v[0], v[1], v[2]);
}

M3 worldToCamera(const placamera::Pose& pose)
{
    M3 r;
    for (int i = 0; i < 9; ++i)
        r(i % 3, i / 3) = pose.cameraToWorldRotation[i];
    return r;
}

M3 skew(const V3& v)
{
    M3 s = M3::Zero();
    for (int i = 0; i < 3; ++i)
    {
        s((i + 1) % 3, (i + 2) % 3) = -v(i);
        s((i + 2) % 3, (i + 1) % 3) = v(i);
    }
    return s;
}

struct Rotation
{
    M3 r, leftJacobian;

    explicit Rotation(const V3& omega)
    {
        const double a = omega.norm(), aa = a * a;
        const double u = a < 1e-4 ? 1 - aa / 6 : std::sin(a) / a;
        const double v = a < 1e-4 ? 0.5 - aa / 24 : (1 - std::cos(a)) / aa;
        const double w = a < 1e-4 ? 1.0 / 6 - aa / 120 : (1 - u) / aa;
        const M3 k = skew(omega), k2 = k * k;
        r = M3::Identity() + k * u + k2 * v;
        leftJacobian = M3::Identity() + k * v + k2 * w;
    }
};

struct Point
{
    V3 p; // [X/Z, Y/Z, 1/Z] in the first camera
    Mat<4, 1> measured;
};

std::optional<Point> initialize(const BearingPair& rays, const M3& r, const V3& center,
                                const Intrinsic& a, const Intrinsic& b)
{
    if (rays.a[2] <= 0 || rays.b[2] <= 0)
        return {};
    const V3 x = vector(rays.a) / rays.a[2], y = vector(rays.b) / rays.b[2], rc = r * center;
    Mat<4, 4> design = Mat<4, 4>::Zero();
    const double f[4]{a.focalX, a.focalY, b.focalX, b.focalY};
    for (int i = 0; i < 2; ++i)
    {
        design(i, i) = -f[i];
        design(i, 2) = f[i] * x(i);
        for (int j = 0; j < 3; ++j)
            design(i + 2, j) = f[i + 2] * (y(i) * r(2, j) - r(i, j));
        design(i + 2, 3) = f[i + 2] * (rc(i) - y(i) * rc(2));
    }
    const auto svd = design.jacobiSvd<plamatrix::ComputeFullV>();
    if (svd.info() != plamatrix::Success)
        return {};
    const auto& v = svd.matrixV();
    if (std::abs(v(2, 3)) < 1e-12)
        return {};
    return Point{V3(v(0, 3), v(1, 3), v(3, 3)) / v(2, 3),
                 Mat<4, 1>(x(0), x(1), y(0), y(1))};
}

// After eliminating each point the normal equations are only 6 by 6.
// The positive LM diagonal also resolves the free baseline scale locally.
struct Elimination
{
    Mat<3, 6> gain;
    V3 offset;
};
struct System
{
    Mat<6, 6> h = Mat<6, 6>::Zero();
    Mat<6, 1> g = Mat<6, 1>::Zero();
    std::vector<Elimination> points;
};

double linearize(std::span<const Point> points, const Rotation& rot, const V3& center,
                 const Intrinsic& a, const Intrinsic& b, double damping, System* system)
{
    const auto& r = rot.r;
    const V3 rc = r * center;
    double cost = 0;
    if (system)
        system->points.reserve(points.size());
    for (const auto& point : points)
    {
        const auto& p = point.p;
        const V3 q = r * V3(p(0), p(1), 1.0) - rc * p(2);
        if (std::abs(q(2)) < 1e-12)
            return std::numeric_limits<double>::infinity();
        const double x = q(0) / q(2), y = q(1) / q(2);
        const auto& obs = point.measured;
        const Mat<4, 1> residual(a.focalX * (p(0) - obs(0)), a.focalY * (p(1) - obs(1)),
                                 b.focalX * (x - obs(2)), b.focalY * (y - obs(3)));
        cost += residual.squaredNorm();
        if (!system)
            continue;

        // Differentiate the quotient in camera 2. Camera 1 is fixed.
        const M3 angular = skew(q) * rot.leftJacobian;
        Mat<4, 6> camera = Mat<4, 6>::Zero();
        Mat<4, 3> structure = Mat<4, 3>::Zero();
        structure(0, 0) = a.focalX;
        structure(1, 1) = a.focalY;
        for (int i = 0; i < 2; ++i)
        {
            const double value = i ? y : x, factor = (i ? b.focalY : b.focalX) / q(2);
            for (int j = 0; j < 3; ++j)
            {
                const double d = factor * (r(i, j) - value * r(2, j));
                camera(i + 2, j) = factor * (value * angular(2, j) - angular(i, j));
                camera(i + 2, j + 3) = -p(2) * d;
                structure(i + 2, j) = j < 2 ? d : factor * (value * rc(2) - rc(i));
            }
        }
        M3 v = structure.transpose() * structure;
        Mat<6, 6> u = camera.transpose() * camera;
        const Mat<3, 6> w = structure.transpose() * camera;
        for (int j = 0; j < 3; ++j)
            v(j, j) *= 1 + damping;
        for (int j = 0; j < 6; ++j)
            u(j, j) *= 1 + damping;
        const plamatrix::LLT<M3> llt(v);
        if (llt.info() != plamatrix::Success)
            return std::numeric_limits<double>::infinity();
        const V3 g = structure.transpose() * residual;
        Elimination e{llt.solve(w), llt.solve(g)};
        system->h += u - w.transpose() * e.gain;
        system->g += w.transpose() * e.offset - camera.transpose() * residual;
        system->points.push_back(e);
    }
    return cost;
}
} // namespace

std::optional<placamera::Pose> refineRelativePose(const placamera::Pose& initial,
                                                  std::span<const BearingPair> bearings,
                                                  const placamera::FramePinholeModel& first,
                                                  const placamera::FramePinholeModel& second,
                                                  const Callbacks& callbacks)
{
    const auto& a = first.pinholeDefinition().intrinsics();
    const auto& b = second.pinholeDefinition().intrinsics();
    const M3 r = worldToCamera(initial);
    const plamatrix::AngleAxisd axis(r);
    V3 omega = axis.axis() * axis.angle(), center = vector(initial.center);
    std::vector<Point> points;
    for (const auto& rays : bearings)
        if (auto point = initialize(rays, r, center, a, b))
            points.push_back(*point);
    if (points.size() < 8)
        return {};

    double damping = 1e-3;
    for (int attempt = 0; attempt < 100 && damping <= 1e12; ++attempt)
    {
        if (callbacks.cancelled())
            return {};
        System system;
        const double cost = linearize(points, Rotation(omega), center, a, b, damping, &system);
        if (!std::isfinite(cost))
            return {};
        const plamatrix::LLT<Mat<6, 6>> factor(system.h);
        if (factor.info() != plamatrix::Success)
        {
            damping *= 10;
            continue;
        }
        const Mat<6, 1> delta = factor.solve(system.g);
        const V3 nextOmega = omega + V3(delta(0), delta(1), delta(2));
        const V3 nextCenter = center + V3(delta(3), delta(4), delta(5));
        double norm = center.squaredNorm() + omega.squaredNorm(), update = delta.squaredNorm();
        auto trial = points;
        for (std::size_t i = 0; i < trial.size(); ++i)
        {
            const auto& e = system.points[i];
            const V3 dp = e.offset + e.gain * delta;
            trial[i].p -= dp;
            norm += points[i].p.squaredNorm();
            update += dp.squaredNorm();
        }
        if (!(linearize(trial, Rotation(nextOmega), nextCenter, a, b, 0, nullptr) < cost))
        {
            damping *= 10;
            continue;
        }
        omega = nextOmega;
        center = nextCenter;
        points.swap(trial);
        damping *= 0.1;
        if (update <= 1e-12 * norm)
            break;
    }
    if (!(center.squaredNorm() > 1e-12) || !center.allFinite() || !omega.allFinite())
        return {};
    const Rotation final(omega);
    placamera::RotationMatrix cameraToWorld{};
    for (int i = 0; i < 9; ++i)
        cameraToWorld[i] = final.r(i % 3, i / 3);
    return placamera::Pose::create(first.groundFrame(), {center(0), center(1), center(2)}, cameraToWorld);
}

std::size_t parallaxSupport(const placamera::Pose& pose, std::span<const BearingPair> bearings,
                            const placamera::FramePinholeModel& first,
                            const placamera::FramePinholeModel& second)
{
    // Reclassify all original matches after refinement. Cheirality decides
    // the pose sign, but a parallax vote is independent of that sign.
    const M3 r = worldToCamera(pose);
    const V3 c = vector(pose.center);
    const M3 essential = r * skew(c);
    const auto& a = first.pinholeDefinition().intrinsics();
    const auto& b = second.pinholeDefinition().intrinsics();
    const auto accepts = [](const V3& line, const V3& p, const auto& model) {
        const auto& intr = model.pinholeDefinition().intrinsics();
        const auto size = model.imageSize();
        const double threshold = 0.002 * (double(size.samples) + size.lines);
        const double x = line(0) / intr.focalX, y = line(1) / intr.focalY;
        const double distance = line.dot(p) / p(2);
        return distance * distance < threshold * threshold * (x * x + y * y);
    };
    std::size_t support = 0;
    const double cosine = std::cos(2 * std::numbers::pi / 180);
    for (const auto& rays : bearings)
    {
        const V3 x = vector(rays.a), y = vector(rays.b);
        if (!accepts(essential * x, y, second) || !accepts(essential.transpose() * y, x, first))
            continue;
        const auto point = initialize(rays, r, c, a, b);
        if (!point)
            continue;
        const V3 u(point->p(0), point->p(1), 1.0);
        const V3 v = u - c * point->p(2);
        if (std::abs(u.dot(v)) < cosine * u.norm() * v.norm())
            ++support;
    }
    return support;
}
} // namespace plasfm::initialization::detail
