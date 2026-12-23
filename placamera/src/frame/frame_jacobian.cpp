#include "placamera/frame_numeric_state.h"

#include "internal/frame_camera_math.h"
#include "../internal/fov_division.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace placamera
{
    namespace
    {
        using namespace internal::frame_detail;
        using Model = FrameProjectionModel;
        using Point = internal::NormalizedCoordinate;
        using Jacobian = FrameProjectionJacobian;
        using Rows = std::array<Vector3, 2>;
        constexpr double Singular = 64 * std::numeric_limits<double>::epsilon();

        Vector3 cross(const Vector3& a, const Vector3& b)
        {
            return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
        }

        double dot(const Vector3& a, const Vector3& b)
        {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        }

        Vector3 scaled(const Vector3& v, double scale)
        {
            return {v[0] * scale, v[1] * scale, v[2] * scale};
        }

        Vector3 subtract(const Vector3& a, const Vector3& b)
        {
            return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
        }

        template <std::size_t N>
        auto compose(const std::array<Point, 2>& a, const std::array<std::array<double, N>, 2>& b)
        {
            std::array<std::array<double, N>, 2> result{};
            for (std::size_t row = 0; row < 2; ++row)
            {
                for (std::size_t col = 0; col < N; ++col)
                {
                    result[row][col] = a[row][0] * b[0][col] + a[row][1] * b[1][col];
                }
            }
            return result;
        }

        bool finiteBlock(const auto& block)
        {
            for (const auto& row : block)
            {
                for (double value : row)
                {
                    if (!std::isfinite(value))
                    {
                        return false;
                    }
                }
            }
            return true;
        }

        // Differentiate the undistorted camera plane. The projection kernel has checked the branch.
        bool planeDerivatives(Model model, const FrameProjectionParameters& shape, const Vector3& p, const Point& plane,
                              Rows& j, decltype(Jacobian::shape)& coefficients)
        {
            const auto [x, y, z] = p;
            const auto [u, v] = plane;
            const double r = std::hypot(x, y);
            const double norm = std::hypot(r, z);
            if (model == Model::Perspective)
            {
                j = {{{1 / z, 0, -u / z}, {0, 1 / z, -v / z}}};
                return true;
            }
            if (model == Model::Spherical || model == Model::Cylindrical)
            {
                const double h = std::hypot(x, z);
                if (h == 0 || (x == 0 && z < 0))
                {
                    return false; // Pole or discontinuity in the longitude coordinate.
                }
                const double dy = model == Model::Spherical ? h / (norm * norm) : 1 / h;
                j = {{{z / (h * h), 0, -x / (h * h)}, {-dy * y * x / (h * h), dy, -dy * y * z / (h * h)}}};
                return true;
            }
            if (model == Model::Unified || model == Model::ExtendedUnified || model == Model::DoubleSphere)
            {
                const auto& s = shape;
                const double t = z + s.xi * norm;
                const double d = std::hypot(std::sqrt(s.beta) * r, t);
                const double denominator = s.alpha * d + (1 - s.alpha) * t;
                const double dt = 1 - s.alpha + s.alpha * t / d;
                const double transverse = s.alpha * s.beta / d + dt * s.xi / norm;
                const Vector3 gradient{x * transverse, y * transverse, dt * (1 + s.xi * z / norm)};
                for (int row = 0; row < 2; ++row)
                {
                    const double factor = -plane[row] / denominator;
                    j[row] = scaled(gradient, factor);
                    j[row][row] += 1 / denominator;
                    if (model != Model::ExtendedUnified)
                    {
                        coefficients[row][0] = factor * dt * norm;
                    }
                    if (model != Model::Unified)
                    {
                        coefficients[row][1] = factor * (d - t);
                    }
                    if (model == Model::ExtendedUnified)
                    {
                        coefficients[row][2] = factor * s.alpha * r * r / (2 * d);
                    }
                }
                return true;
            }
            if (r == 0)
            {
                const double slope = model == Model::Fov ? internal::fovSlope(std::abs(shape.omega)) : 1.0;
                j = {{{slope / z, 0, 0}, {0, slope / z, 0}}};
                return true;
            }

            // Polar map (r,z) -> rho. The transverse eigenvalue is rho/r.
            const double rho = std::hypot(u, v);
            const double a = x / r;
            const double b = y / r;
            double dr = 0;
            double dz = 0;
            if (model == Model::Division)
            {
                // rho*z = r*(1 + lambda*rho^2) on the physical branch.
                const double den = z - 2 * shape.lambda * r * rho;
                if (den <= Singular * std::max(std::abs(z), std::abs(2 * shape.lambda * r * rho)))
                {
                    return false;
                }
                dr = (1 + shape.lambda * rho * rho) / den;
                dz = -rho / den;
                const double dl = r * rho * rho / den;
                coefficients[0][4] = a * dl;
                coefficients[1][4] = b * dl;
            }
            else if (model == Model::Fov)
            {
                const double w = shape.omega;
                const double slope = internal::fovSlope(std::abs(w));
                const double q = w * slope;
                const double den = z * z + q * q * r * r;
                dr = slope * z / den;
                dz = -slope * r / den;
                // Avoid cancellation between atan(q*r/z)/w and its derivative near zero.
                const double t = r / z;
                const double dw = w == 0 ? 0
                                  : std::abs(w) * std::max(1.0, t) < 1e-5
                                      ? w * t * (1.0 - 4 * t * t) / 6
                                      : ((1 + 0.25 * q * q) * r * z / den - rho) / w;
                coefficients[0][3] = a * dw;
                coefficients[1][3] = b * dw;
            }
            else
            {
                double slope = 1;
                if (model == Model::EquisolidFisheye)
                {
                    slope = std::cos(0.5 * std::atan2(r, z));
                }
                else if (model == Model::StereographicFisheye)
                {
                    slope = 1 + rho * rho / 4;
                }
                else if (model == Model::OrthographicFisheye)
                {
                    slope = z / norm;
                }
                dr = slope * z / (norm * norm);
                dz = -slope * r / (norm * norm);
            }
            const double transverse = rho / r;
            const double off = (dr - transverse) * a * b;
            j = {{{dr * a * a + transverse * b * b, off, a * dz}, {off, dr * b * b + transverse * a * a, b * dz}}};
            return true;
        }

        // Parameter derivatives use the explicit calibration layout, even for OpenCV input.
        auto distortionColumns(const BrownConradyDistortion& d, double x, double y)
        {
            if (d.fixedDirection)
            {
                const auto [q, a, b] = internal::fixedDirectionPlane(*d.fixedDirection, x, y);
                return FrameDistortionJacobian{
                    {{x*q, x*q*q, x*q*q*q, 0, a*q, a*q*q, 0, 0},
                     {y*q, y*q*q, y*q*q*q, 0, b*q, b*q*q, 0, 0}}};
            }
            const bool meta = d.tangentialConvention == BrownTangentialConvention::Metashape;
            const double px = meta ? d.tangentialP1 : d.tangentialP2;
            const double py = meta ? d.tangentialP2 : d.tangentialP1;
            const double s = x * x + y * y;
            const double scale = 1 + s * (d.tangentialP3 + s * d.tangentialP4);
            const double xy = 2 * x * y;
            const double xx = s + 2 * x * x;
            const double yy = s + 2 * y * y;
            const double dx = px * xx + py * xy;
            const double dy = px * xy + py * yy;
            return FrameDistortionJacobian{
                {{x * s, x * s * s, x * s * s * s, x * s * s * s * s, xx * scale, xy * scale, dx * s, dx * s * s},
                 {y * s, y * s * s, y * s * s * s, y * s * s * s * s, xy * scale, yy * scale, dy * s, dy * s * s}}};
        }

        bool cameraDerivatives(const auto& lens, const Vector3& p, const ImageCoordinate& image, Jacobian& j)
        {
            const auto& k = lens.intrinsics();
            const auto& d = lens.distortion();
            const Model model = lens.projectionModel();
            Point plane{};
            const auto measured = k.axes.apply(p);
            if (!cameraPlane(model, k.projection, measured, &plane) ||
                !planeDerivatives(model, k.projection, measured, plane, j.ground, j.shape))
            {
                return false;
            }
            if (d.direction == DistortionDirection::ObservedToIdeal)
            {
                const auto& [a, b, c, l, m, n] = k.axes.lower;
                for (auto& row : j.ground)
                    row = {a*row[0] + b*row[1] + l*row[2], c*row[1] + m*row[2], n*row[2]};
            }
            const auto [x, y] = plane;
            const double u = k.uAxisSign;
            const double v = k.vAxisSign;
            const std::array<Point, 2> raster{{{u * k.focalX, u * k.skew}, {0, v * k.focalY}}};
            auto pixel = raster;
            double dx = x;
            double dy = y;
            if (d.direction == DistortionDirection::ObservedToIdeal)
            {
                // Implicit derivative of B(observed, coefficients) = ideal.
                dy = v * (image.line - k.principalY) / k.focalY;
                dx = (u * (image.sample - k.principalX) - k.skew * dy) / k.focalX;
                const auto jac = internal::brownJacobian(d, dx, dy);
                const auto& [a, b] = jac[0];
                const auto& [c, e] = jac[1];
                const double det = a * e - b * c;
                if (!std::isfinite(det) || std::abs(det) <= Singular)
                    return false;
                const std::array<Point, 2> inverse{{{e / det, -b / det}, {-c / det, a / det}}};
                pixel = compose(raster, inverse);
                j.distortion = compose(pixel, distortionColumns(d, dx, dy));
                for (auto& row : j.distortion)
                    for (double& value : row)
                        value = -value;
            }
            else if (usesBrownDistortion(model))
            {
                internal::distort(d, x, y, &dx, &dy);
                pixel = compose(raster, internal::brownJacobian(d, x, y));
                j.distortion = compose(raster, distortionColumns(d, x, y));
            }
            j.intrinsics = {{{u * dx, 1, 0, u * dx, u * dy}, {v * dy, 0, 1, 0, 0}}};
            j.shape = compose(pixel, j.shape);
            j.ground = compose(pixel, j.ground);
            return finiteBlock(j.ground);
        }

        // Transpose of the SO(3) left Jacobian maps an angular gradient to Rodrigues coordinates.
        Vector3 rotationGradient(const Vector3& w, const Vector3& gradient)
        {
            const double theta2 = dot(w, w);
            const double theta = std::sqrt(theta2);
            const double a = theta2 < 1e-6 ? 0.5 - theta2 / 24 : (1 - std::cos(theta)) / theta2;
            const double b = theta2 < 1e-6 ? 1.0 / 6 - theta2 / 120 : (theta - std::sin(theta)) / (theta2 * theta);
            const Vector3 first = cross(w, gradient);
            return subtract(subtract(gradient, scaled(first, a)), scaled(cross(w, first), -b));
        }

        EvaluationResult<Jacobian> projectionJacobian(const auto& camera, const auto& lens,
                                                      const GroundCoordinate& point, const EvaluationOptions& options)
        {
            using Result = EvaluationResult<Jacobian>;
            const auto projected = camera.groundToImage(point, options);
            if (!projected)
            {
                return Result::failure(projected.error());
            }

            const auto& pose = camera.pose();
            const auto& motion = camera.acquisition().rollingShutter;
            const auto mode = camera.acquisition().rollingShutterMode;
            const bool rolling = mode != RollingShutterMode::Disabled;
            const double scan = rolling ? rollingScan(projected.value().image.line, camera.imageSize()) : 0;
            const auto w = scaled(motion.rotationVector, scan);
            const auto rotation = rodrigues(w);
            const auto offset = subtract(point.position, pose.center);
            const auto base = internal::worldToCamera(pose, point.position);
            const auto local = multiply(rotation, subtract(base, scaled(motion.translation, scan)));
            Jacobian j;
            if (!cameraDerivatives(lens, local, projected.value().image, j))
            {
                return Result::failure(CameraErrorCode::OutsideModelDomain, "projection derivative is undefined");
            }

            Point lineGradient{};
            for (int row = 0; row < 2; ++row)
            {
                const auto localGradient = j.ground[row];
                const auto baseGradient = transposeMultiply(rotation, localGradient);
                const auto worldGradient = multiply(pose.cameraToWorldRotation, baseGradient);
                const auto angular = cross(worldGradient, offset);
                j.ground[row] = worldGradient;
                j.pose[row] = {angular[0],        angular[1],        angular[2],
                               -worldGradient[0], -worldGradient[1], -worldGradient[2]};
                if (rolling)
                {
                    const auto torque = cross(local, localGradient);
                    const auto rot =
                        mode == RollingShutterMode::Full ? scaled(rotationGradient(w, torque), scan) : Vector3{};
                    const auto trans = scaled(baseGradient, -scan);
                    j.rollingShutter[row] = {rot[0],   rot[1],   rot[2],
                                             trans[0], trans[1], mode == RollingShutterMode::Full ? trans[2] : 0};
                    lineGradient[row] = (dot(torque, motion.rotationVector) - dot(baseGradient, motion.translation)) *
                                        (2.0 / camera.imageSize().lines);
                }
            }
            if (rolling)
            {
                // Implicit differentiation of line = project(point, line).line.
                const double divisor = 1 - lineGradient[1];
                if (std::abs(divisor) <= Singular)
                {
                    return Result::failure(CameraErrorCode::NonConvergence, "singular rolling-shutter projection");
                }
                const auto adjust = [&](auto& block) {
                    for (std::size_t col = 0; col < block[0].size(); ++col)
                    {
                        block[1][col] /= divisor;
                        block[0][col] += lineGradient[0] * block[1][col];
                    }
                };
                adjust(j.ground);
                adjust(j.pose);
                adjust(j.intrinsics);
                adjust(j.distortion);
                adjust(j.shape);
                adjust(j.rollingShutter);
            }
            if (!finiteBlock(j.ground) || !finiteBlock(j.pose) || !finiteBlock(j.intrinsics) ||
                !finiteBlock(j.distortion) || !finiteBlock(j.shape) || !finiteBlock(j.rollingShutter))
            {
                return Result::failure(CameraErrorCode::OutsideModelDomain, "non-finite frame derivative");
            }
            return Result::success(j, projected.achievedPrecisionPixels());
        }

        EvaluationResult<FrameBearingJacobian> bearingJacobian(const auto& camera, const auto& lens,
                                                               const ImageCoordinate& image,
                                                               const EvaluationOptions& options)
        {
            using Result = EvaluationResult<FrameBearingJacobian>;
            const auto ray = camera.imageToImagingLocus(image, options);
            if (!ray)
            {
                return Result::failure(ray.error());
            }
            const auto& pose = camera.pose().cameraToWorldRotation;
            const bool rolling = camera.acquisition().rollingShutterMode != RollingShutterMode::Disabled;
            const auto omega = rolling ? camera.acquisition().rollingShutter.rotationVector : Vector3{};
            const auto rotation = rodrigues(scaled(omega, rollingScan(image.line, camera.imageSize())));
            const auto local = multiply(rotation, transposeMultiply(pose, ray.value().direction));
            Jacobian j;
            if (!cameraDerivatives(lens, local, image, j))
            {
                return Result::failure(CameraErrorCode::OutsideModelDomain, "bearing derivative is undefined");
            }

            // Invert the differential on the unit sphere, appending local^T db = 0 as the third row.
            const auto& [u, v] = j.ground;
            const auto ds = cross(v, local);
            const auto dl = cross(local, u);
            const double det = dot(u, ds);
            if (!std::isfinite(det) || std::abs(det) <= Singular * std::sqrt(dot(u, u) * dot(v, v)))
            {
                return Result::failure(CameraErrorCode::OutsideModelDomain, "singular bearing derivative");
            }
            const auto toWorld = [&](const Vector3& direction) {
                return multiply(pose, transposeMultiply(rotation, direction));
            };
            const auto sample = toWorld(scaled(ds, 1 / det));
            const auto line =
                toWorld(subtract(scaled(dl, 1 / det), scaled(cross(omega, local), 2.0 / camera.imageSize().lines)));
            const FrameBearingJacobian result{{{sample[0], line[0]}, {sample[1], line[1]}, {sample[2], line[2]}}};
            if (!finiteBlock(result))
            {
                return Result::failure(CameraErrorCode::OutsideModelDomain, "non-finite bearing derivative");
            }
            return Result::success(result, ray.achievedPrecisionPixels());
        }
    } // namespace

    template <class T>
    static EvaluationResult<T> extract(const EvaluationResult<FrameProjectionJacobian>& jac,
                                       T FrameProjectionJacobian::* block)
    {
        if (!jac)
        {
            return EvaluationResult<T>::failure(jac.error());
        }
        return EvaluationResult<T>::success(jac.value().*block, jac.achievedPrecisionPixels());
    }

    EvaluationResult<FrameProjectionJacobian> FramePinholeModel::groundToImageJacobian(
        const GroundCoordinate& point, const EvaluationOptions& options) const
    {
        return projectionJacobian(*this, *_definition, point, options);
    }

    EvaluationResult<FrameBearingJacobian> FramePinholeModel::imageToBearingJacobian(
        const ImageCoordinate& point, const EvaluationOptions& options) const
    {
        return bearingJacobian(*this, *_definition, point, options);
    }

    EvaluationResult<FramePoseJacobian> FramePinholeModel::poseJacobian(const GroundCoordinate& point,
                                                                        const EvaluationOptions& options) const
    {
        return extract(groundToImageJacobian(point, options), &FrameProjectionJacobian::pose);
    }

    EvaluationResult<FrameIntrinsicsJacobian> FramePinholeModel::intrinsicsJacobian(
        const GroundCoordinate& point, const EvaluationOptions& options) const
    {
        return extract(groundToImageJacobian(point, options), &FrameProjectionJacobian::intrinsics);
    }

    EvaluationResult<FrameDistortionJacobian> FramePinholeModel::distortionJacobian(
        const GroundCoordinate& point, const EvaluationOptions& options) const
    {
        return extract(groundToImageJacobian(point, options), &FrameProjectionJacobian::distortion);
    }

    EvaluationResult<FrameProjectionJacobian> FramePinholeNumericState::groundToImageJacobian(
        const GroundCoordinate& point, const EvaluationOptions& options) const
    {
        return projectionJacobian(*this, *this, point, options);
    }

    EvaluationResult<FrameBearingJacobian> FramePinholeNumericState::imageToBearingJacobian(
        const ImageCoordinate& point, const EvaluationOptions& options) const
    {
        return bearingJacobian(*this, *this, point, options);
    }

    EvaluationResult<FramePoseJacobian> FramePinholeNumericState::poseJacobian(const GroundCoordinate& point,
                                                                               const EvaluationOptions& options) const
    {
        return extract(groundToImageJacobian(point, options), &FrameProjectionJacobian::pose);
    }

    EvaluationResult<FrameIntrinsicsJacobian> FramePinholeNumericState::intrinsicsJacobian(
        const GroundCoordinate& point, const EvaluationOptions& options) const
    {
        return extract(groundToImageJacobian(point, options), &FrameProjectionJacobian::intrinsics);
    }

    EvaluationResult<FrameDistortionJacobian> FramePinholeNumericState::distortionJacobian(
        const GroundCoordinate& point, const EvaluationOptions& options) const
    {
        return extract(groundToImageJacobian(point, options), &FrameProjectionJacobian::distortion);
    }

} // namespace placamera
