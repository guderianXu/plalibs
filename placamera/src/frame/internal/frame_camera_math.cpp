#include "frame_camera_math.h"
#include "kernel_brown.h"

#include "../../internal/fov_division.h"
#include "../../internal/radial_polynomial.h"

#include <algorithm>
#include <cmath>

namespace placamera::internal
{
    namespace frame_detail
    {

        constexpr double MinimumDirectionNorm = 1.0e-28;
        constexpr double Pi = 3.141592653589793238462643383279502884;
        constexpr double HalfPi = Pi * 0.5;

        bool usesBrownDistortion(FrameProjectionModel model) noexcept
        {
            return model != FrameProjectionModel::Spherical && model != FrameProjectionModel::Cylindrical;
        }

        bool requiresPositiveDepth(FrameProjectionModel model) noexcept
        {
            return model == FrameProjectionModel::Perspective || model == FrameProjectionModel::Fisheye;
        }

        ImageCoordinate pixelFromPlane(const FrameIntrinsics& intrinsics, double x, double y) noexcept
        {
            return {static_cast<double>(intrinsics.uAxisSign) * (intrinsics.focalX * x + intrinsics.skew * y) +
                        intrinsics.principalX,
                    static_cast<double>(intrinsics.vAxisSign) * intrinsics.focalY * y + intrinsics.principalY};
        }

        NormalizedCoordinate
        planeFromPixel(const FrameIntrinsics& intrinsics,
                       const std::optional<PrincipalPointDecomposition>& principalPointDecomposition,
                       const ImageCoordinate& image) noexcept
        {
            double center_x = intrinsics.principalX;
            double center_y = intrinsics.principalY;
            double cx_offset = 0.0;
            double cy_offset = 0.0;
            if (principalPointDecomposition)
            {
                const PrincipalPointDecomposition& principal = *principalPointDecomposition;
                if (principal.imageCenterX + principal.cxOffset == intrinsics.principalX)
                {
                    center_x = principal.imageCenterX;
                    cx_offset = principal.cxOffset;
                }
                if (principal.imageCenterY + principal.cyOffset == intrinsics.principalY)
                {
                    center_y = principal.imageCenterY;
                    cy_offset = principal.cyOffset;
                }
            }
            const double y =
                static_cast<double>(intrinsics.vAxisSign) * ((image.line - center_y) - cy_offset) / intrinsics.focalY;
            const double x = (static_cast<double>(intrinsics.uAxisSign) * ((image.sample - center_x) - cx_offset) -
                              intrinsics.skew * y) /
                             intrinsics.focalX;
            return {x, y};
        }

        RotationMatrix rodrigues(const Vector3& vector) noexcept
        {
            const double wx = vector[0];
            const double wy = vector[1];
            const double wz = vector[2];
            const double theta_squared = wx * wx + wy * wy + wz * wz;
            if (theta_squared < 1.0e-20)
            {
                return {1.0, -wz, wy, wz, 1.0, -wx, -wy, wx, 1.0};
            }
            const double theta = std::sqrt(theta_squared);
            const double sine_over_theta = std::sin(theta) / theta;
            const double one_minus_cosine_over_theta_squared = (1.0 - std::cos(theta)) / theta_squared;
            return {1.0 - one_minus_cosine_over_theta_squared * (wy * wy + wz * wz),
                    one_minus_cosine_over_theta_squared * wx * wy - sine_over_theta * wz,
                    one_minus_cosine_over_theta_squared * wx * wz + sine_over_theta * wy,
                    one_minus_cosine_over_theta_squared * wx * wy + sine_over_theta * wz,
                    1.0 - one_minus_cosine_over_theta_squared * (wx * wx + wz * wz),
                    one_minus_cosine_over_theta_squared * wy * wz - sine_over_theta * wx,
                    one_minus_cosine_over_theta_squared * wx * wz - sine_over_theta * wy,
                    one_minus_cosine_over_theta_squared * wy * wz + sine_over_theta * wx,
                    1.0 - one_minus_cosine_over_theta_squared * (wx * wx + wy * wy)};
        }

        Vector3 multiply(const RotationMatrix& rotation, const Vector3& vector) noexcept
        {
            return {rotation[0] * vector[0] + rotation[1] * vector[1] + rotation[2] * vector[2],
                    rotation[3] * vector[0] + rotation[4] * vector[1] + rotation[5] * vector[2],
                    rotation[6] * vector[0] + rotation[7] * vector[1] + rotation[8] * vector[2]};
        }

        Vector3 transposeMultiply(const RotationMatrix& rotation, const Vector3& vector) noexcept
        {
            return {rotation[0] * vector[0] + rotation[3] * vector[1] + rotation[6] * vector[2],
                    rotation[1] * vector[0] + rotation[4] * vector[1] + rotation[7] * vector[2],
                    rotation[2] * vector[0] + rotation[5] * vector[1] + rotation[8] * vector[2]};
        }

        double rollingScan(double line, const ImageSize& imageSize) noexcept
        {
            double scan = line / static_cast<double>(imageSize.lines);
            return scan + scan - 1.0;
        }

        Vector3 applyRollingMotion(const RollingShutterMotion& motion, const Vector3& camera, double scan) noexcept
        {
            const Vector3 translated{camera[0] - motion.translation[0] * scan,
                                     camera[1] - motion.translation[1] * scan,
                                     camera[2] - motion.translation[2] * scan};
            const Vector3 scaled_rotation{
                motion.rotationVector[0] * scan, motion.rotationVector[1] * scan, motion.rotationVector[2] * scan};
            return multiply(rodrigues(scaled_rotation), translated);
        }

        // For all three sphere-based models, use the inverse branch connected to the forward optical axis.
        // See Usenko et al., The Double Sphere Camera Model, equations (7)–(23) and (40)–(51).
        bool sphereProjection(FrameProjectionModel model,
                              const FrameProjectionParameters& shape,
                              const Vector3& camera,
                              NormalizedCoordinate* plane) noexcept
        {
            if (shape.frontHemisphereOnly && camera[2] <= 0.0)
            {
                return false;
            }
            const double norm = std::hypot(camera[0], camera[1], camera[2]);
            if (!std::isfinite(norm) || norm <= std::sqrt(MinimumDirectionNorm))
            {
                return false;
            }
            const double x = camera[0] / norm;
            const double y = camera[1] / norm;
            const double z = camera[2] / norm;
            if (shape.xi > 1.0 && z <= -1.0 / shape.xi)
            {
                return false;
            }

            const double shifted_z = z + shape.xi;
            const double alpha = shape.alpha;
            const double distance = std::hypot(std::sqrt(shape.beta) * std::hypot(x, y), shifted_z);
            const double branch = std::min(alpha, 1.0 - alpha) / std::max(alpha, 1.0 - alpha);
            const double denominator = alpha * distance + (1.0 - alpha) * shifted_z;
            if (denominator <= 0.0 ||
                (model != FrameProjectionModel::Unified && shifted_z <= -branch * distance))
            {
                return false;
            }
            *plane = {x / denominator, y / denominator};
            return std::isfinite((*plane)[0]) && std::isfinite((*plane)[1]);
        }

        bool sphereBearing(FrameProjectionModel model,
                           const FrameProjectionParameters& shape,
                           double x,
                           double y,
                           Vector3* bearing) noexcept
        {
            const double radius = std::hypot(x, y);
            double mz = 1.0;
            if (shape.alpha != 0.0)
            {
                const double alpha = shape.alpha;
                const double scaled_radius = std::sqrt(shape.beta) * radius;
                const double scaled_radius_squared = scaled_radius * scaled_radius;
                const double discriminant = 1.0 - (2.0 * alpha - 1.0) * scaled_radius_squared;
                if (!std::isfinite(discriminant) || discriminant <= 0.0)
                {
                    return false;
                }
                mz = (1.0 - alpha * alpha * scaled_radius_squared) /
                     (alpha * std::sqrt(discriminant) + (1.0 - alpha));
            }
            if (shape.xi == 0.0)
            {
                *bearing = {x, y, mz};
            }
            else
            {
                // Intersect the ray from the shifted centre with the unit sphere.
                const double norm = std::hypot(radius, mz);
                const double axial = mz / norm;
                const double transverse = (radius / norm) * shape.xi;
                const double discriminant = 1.0 - transverse * transverse;
                if (!std::isfinite(discriminant) || discriminant <= 0.0)
                {
                    return false;
                }
                const double projection = shape.xi * axial;
                const double root = std::sqrt(discriminant);
                const double length = projection < 0.0
                                          ? (1.0 - shape.xi * shape.xi) / (root - projection)
                                          : projection + root;
                if (length <= 0.0)
                {
                    return false;
                }
                *bearing = {length * (x / norm), length * (y / norm), length * axial - shape.xi};
            }
            NormalizedCoordinate unused_plane{};
            return sphereProjection(model, shape, *bearing, &unused_plane);
        }

        bool cameraPlane(FrameProjectionModel model,
                         const FrameProjectionParameters& shape,
                         const Vector3& camera,
                         NormalizedCoordinate* plane) noexcept
        {
            const double x = camera[0];
            const double y = camera[1];
            const double z = camera[2];
            if (model == FrameProjectionModel::Fov || model == FrameProjectionModel::Division)
            {
                *plane = model == FrameProjectionModel::Fov ? projectFov(shape.omega, camera)
                                                           : projectDivision(shape.lambda, camera);
                return std::isfinite((*plane)[0]) && std::isfinite((*plane)[1]);
            }
            if (model == FrameProjectionModel::Perspective)
            {
                if (!std::isfinite(z) || std::abs(z) < 1.0e-9)
                {
                    return false;
                }
                *plane = {x / z, y / z};
                return std::isfinite((*plane)[0]) && std::isfinite((*plane)[1]);
            }
            if (model == FrameProjectionModel::OrthographicFisheye)
            {
                const double norm = std::hypot(x, y, z);
                if (z < 0.0 || !std::isfinite(norm) || norm <= std::sqrt(MinimumDirectionNorm))
                {
                    return false;
                }
                *plane = {x / norm, y / norm};
                return true;
            }
            if (model == FrameProjectionModel::Fisheye || model == FrameProjectionModel::EquidistantFisheye ||
                model == FrameProjectionModel::EquisolidFisheye || model == FrameProjectionModel::StereographicFisheye)
            {
                if (model == FrameProjectionModel::Fisheye && z <= 0.0)
                {
                    return false;
                }
                const double radius = std::hypot(x, y);
                const double norm_squared = radius * radius + z * z;
                if (!std::isfinite(norm_squared) || norm_squared <= MinimumDirectionNorm)
                {
                    return false;
                }
                if (radius == 0.0)
                {
                    if (z <= 0.0)
                    {
                        return false;
                    }
                    *plane = {0.0, 0.0};
                    return true;
                }
                if (model == FrameProjectionModel::StereographicFisheye)
                {
                    const double norm = std::sqrt(norm_squared);
                    const double image_radius = z < 0.0 ? 2.0 * ((norm - z) / radius) : 2.0 * (radius / (norm + z));
                    *plane = {(x / radius) * image_radius, (y / radius) * image_radius};
                    return std::isfinite((*plane)[0]) && std::isfinite((*plane)[1]);
                }
                const double theta = std::atan2(radius, z);
                const double image_radius =
                    model == FrameProjectionModel::EquisolidFisheye ? 2.0 * std::sin(theta * 0.5) : theta;
                const double scale = image_radius / radius;
                *plane = {x * scale, y * scale};
                return std::isfinite((*plane)[0]) && std::isfinite((*plane)[1]);
            }
            if (model == FrameProjectionModel::Spherical)
            {
                const double horizontal = std::hypot(x, z);
                const double norm_squared = horizontal * horizontal + y * y;
                if (!std::isfinite(norm_squared) || norm_squared <= MinimumDirectionNorm)
                {
                    return false;
                }
                *plane = {std::atan2(x, z), std::atan2(y, horizontal)};
                return true;
            }
            if (model == FrameProjectionModel::Cylindrical)
            {
                const double horizontal = std::hypot(x, z);
                if (!std::isfinite(horizontal) || horizontal <= 0.0)
                {
                    return false;
                }
                *plane = {std::atan2(x, z), y / horizontal};
                return std::isfinite((*plane)[1]);
            }
            if (model == FrameProjectionModel::Unified || model == FrameProjectionModel::ExtendedUnified ||
                model == FrameProjectionModel::DoubleSphere)
            {
                return sphereProjection(model, shape, camera, plane);
            }
            return false;
        }

        EvaluationResult<ImageCoordinate> projectCameraPoint(const FrameIntrinsics& intrinsics,
                                                              const BrownConradyDistortion& distortion,
                                                              FrameProjectionModel model,
                                                              const Vector3& camera,
                                                              const EvaluationOptions& options)
        {
            using Result = EvaluationResult<ImageCoordinate>;
            const bool reverse = distortion.direction == DistortionDirection::ObservedToIdeal;
            const auto measured = reverse ? intrinsics.axes.apply(camera) : camera;
            NormalizedCoordinate plane{};
            if ((reverse && model == FrameProjectionModel::EquidistantFisheye && measured[2] <= 0.0) ||
                !cameraPlane(model, intrinsics.projection, measured, &plane))
            {
                return Result::failure(CameraErrorCode::OutsideModelDomain, "point outside the projection domain");
            }
            auto [x, y] = plane;
            double precision = 0.0;
            if (reverse)
            {
                // Solve the correction polynomial for the observed point.
                const auto observed = invertBrown(intrinsics, distortion, plane, pixelFromPlane(intrinsics, x, y), options);
                if (!observed)
                    return Result::failure(observed.error());
                x = observed.value()[0];
                y = observed.value()[1];
                precision = observed.achievedPrecisionPixels();
            }
            else if (usesBrownDistortion(model))
            {
                distort(distortion, plane[0], plane[1], &x, &y);
            }
            const auto image = pixelFromPlane(intrinsics, x, y);
            if (!finiteImage(image))
                return Result::failure(CameraErrorCode::OutsideModelDomain, "non-finite projected point");
            return Result::success(image, precision);
        }

        EvaluationResult<Vector3>
        cameraBearing(const FrameIntrinsics& intrinsics,
                      const BrownConradyDistortion& distortion,
                      const std::optional<PrincipalPointDecomposition>& principalPointDecomposition,
                      FrameProjectionModel model,
                      bool depthAxisFlipped,
                      const ImageCoordinate& image,
                      double radialLimit,
                      const EvaluationOptions& options)
        {
            const auto plane_result =
                undistort(intrinsics, distortion, model, principalPointDecomposition, image, options, radialLimit);
            if (!plane_result)
            {
                return EvaluationResult<Vector3>::failure(plane_result.errorCode(), plane_result.message());
            }
            const double x = plane_result.value()[0];
            const double y = plane_result.value()[1];
            double achieved_precision = plane_result.achievedPrecisionPixels();
            Vector3 bearing{};
            if (model == FrameProjectionModel::Perspective)
            {
                const double z = depthAxisFlipped ? -1.0 : 1.0;
                bearing = {x * z, y * z, z};
            }
            else if (model == FrameProjectionModel::Fov || model == FrameProjectionModel::Division)
            {
                const auto ray = model == FrameProjectionModel::Fov ? liftFov(intrinsics.projection.omega, {x, y})
                                                                    : liftDivision(intrinsics.projection.lambda, {x, y});
                if (!ray)
                {
                    return EvaluationResult<Vector3>::failure(CameraErrorCode::OutsideModelDomain,
                                                              "pixel is outside the invertible radial domain");
                }
                bearing = *ray;
            }
            else if (model == FrameProjectionModel::OrthographicFisheye)
            {
                const double radius = std::hypot(x, y);
                if (radius <= 1.0)
                {
                    bearing = {x, y, std::sqrt((1.0 - radius) * (1.0 + radius))};
                }
                else
                {
                    // Pixel rounding and Brown inversion can place a true horizon ray slightly outside the unit disk.
                    bearing = {x / radius, y / radius, 0.0};
                    const auto projected = projectCameraPoint(intrinsics, distortion, model, bearing, options);
                    if (!projected)
                    {
                        return EvaluationResult<Vector3>::failure(CameraErrorCode::OutsideModelDomain,
                                                                  "invalid orthographic horizon ray");
                    }
                    const auto boundary = projected.value();
                    achieved_precision = std::max(std::abs(boundary.sample - image.sample),
                                                  std::abs(boundary.line - image.line));
                    if (achieved_precision > options.desiredPrecisionPixels)
                    {
                        return EvaluationResult<Vector3>::failure(
                            CameraErrorCode::OutsideModelDomain, "pixel lies outside the orthographic projection domain");
                    }
                }
            }
            else if (model == FrameProjectionModel::Fisheye || model == FrameProjectionModel::EquidistantFisheye ||
                     model == FrameProjectionModel::EquisolidFisheye ||
                     model == FrameProjectionModel::StereographicFisheye)
            {
                const double radius = std::hypot(x, y);
                if ((model == FrameProjectionModel::Fisheye && radius >= HalfPi) ||
                    (model == FrameProjectionModel::EquidistantFisheye &&
                     radius >= (distortion.direction == DistortionDirection::ObservedToIdeal ? HalfPi : Pi)) ||
                    (model == FrameProjectionModel::EquisolidFisheye && radius >= 2.0))
                {
                    return EvaluationResult<Vector3>::failure(
                        CameraErrorCode::OutsideModelDomain,
                        "fisheye pixel lies outside the invertible projection domain");
                }
                double theta = radius;
                if (model == FrameProjectionModel::EquisolidFisheye)
                {
                    theta = 2.0 * std::asin(radius * 0.5);
                }
                else if (model == FrameProjectionModel::StereographicFisheye)
                {
                    theta = 2.0 * std::atan(radius * 0.5);
                }
                if (model == FrameProjectionModel::Fisheye)
                {
                    if (radius == 0.0)
                    {
                        bearing = {0.0, 0.0, 1.0};
                    }
                    else
                    {
                        const double scale = std::tan(theta) / radius;
                        bearing = {x * scale, y * scale, 1.0};
                    }
                }
                else
                {
                    const double scale = radius > 0.0 ? std::sin(theta) / radius : 1.0;
                    bearing = {x * scale, y * scale, std::cos(theta)};
                }
            }
            else if (model == FrameProjectionModel::Spherical)
            {
                if (std::abs(x) > Pi || std::abs(y) > HalfPi || (std::abs(y) == HalfPi && x != 0.0))
                {
                    return EvaluationResult<Vector3>::failure(
                        CameraErrorCode::OutsideModelDomain,
                        "spherical pixel lies outside the longitude/latitude projection domain");
                }
                const double cos_latitude = std::cos(y);
                bearing = {std::sin(x) * cos_latitude, std::sin(y), std::cos(x) * cos_latitude};
            }
            else if (model == FrameProjectionModel::Cylindrical)
            {
                if (std::abs(x) > Pi)
                {
                    return EvaluationResult<Vector3>::failure(
                        CameraErrorCode::OutsideModelDomain,
                        "cylindrical pixel lies outside the longitude projection domain");
                }
                bearing = {std::sin(x), y, std::cos(x)};
            }
            else if (model == FrameProjectionModel::Unified || model == FrameProjectionModel::ExtendedUnified ||
                     model == FrameProjectionModel::DoubleSphere)
            {
                if (!sphereBearing(model, intrinsics.projection, x, y, &bearing))
                {
                    return EvaluationResult<Vector3>::failure(
                        CameraErrorCode::OutsideModelDomain, "pixel lies outside the invertible sphere projection domain");
                }
            }
            else
            {
                return EvaluationResult<Vector3>::failure(CameraErrorCode::UnsupportedModel,
                                                          "frame projection model is unsupported");
            }
            if (distortion.direction == DistortionDirection::ObservedToIdeal)
                bearing = intrinsics.axes.solve(bearing);
            const double norm_squared = bearing[0] * bearing[0] + bearing[1] * bearing[1] + bearing[2] * bearing[2];
            if (!std::isfinite(norm_squared) || norm_squared <= MinimumDirectionNorm)
            {
                return EvaluationResult<Vector3>::failure(CameraErrorCode::OutsideModelDomain,
                                                          "camera bearing is outside the projection domain");
            }
            const double inverse_norm = 1.0 / std::sqrt(norm_squared);
            for (double& value : bearing)
            {
                value *= inverse_norm;
            }
            return EvaluationResult<Vector3>::success(bearing, achieved_precision);
        }

    } // namespace frame_detail

    using namespace frame_detail;

    double frameRadialLimit(FrameProjectionModel model, const BrownConradyDistortion& distortion) noexcept
    {
        if (model != FrameProjectionModel::Fisheye || distortion.tangentialP1 != 0.0 || distortion.tangentialP2 != 0.0)
        {
            return 0.0;
        }
        const double coefficients[] = {
            distortion.radialK1, distortion.radialK2, distortion.radialK3, distortion.radialK4};
        return radialBranchLimit(coefficients, std::size(coefficients), HalfPi);
    }

    bool finiteVector(const Vector3& value) noexcept
    {
        return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]);
    }

    bool finiteImage(const ImageCoordinate& value) noexcept
    {
        return std::isfinite(value.sample) && std::isfinite(value.line);
    }

    bool insideImage(const ImageCoordinate& value, const ImageSize& size) noexcept
    {
        return value.sample >= 0.0 && value.line >= 0.0 && value.sample < static_cast<double>(size.samples) &&
               value.line < static_cast<double>(size.lines);
    }

    bool validOptions(const EvaluationOptions& options) noexcept
    {
        return std::isfinite(options.desiredPrecisionPixels) && options.desiredPrecisionPixels > 0.0 &&
               options.maximumIterations > 0;
    }

    FixedDirectionPlane fixedDirectionPlane(const FixedDirectionDecentering& fixed, double x, double y) noexcept
    {
        // The Apollo 15 mapping camera is one example of this pinhole lens correction.
        // Use the same length unit on both axes before evaluating the physical radius.
        const double u = fixed.aspect * x;
        return {u*u + y*y, -std::sin(fixed.phiRadians) / fixed.aspect, std::cos(fixed.phiRadians)};
    }

    std::array<NormalizedCoordinate, 2>
    brownJacobian(const BrownConradyDistortion& d, double x, double y) noexcept
    {
        const auto j = kernel::detail::derivative(kernelBrown(d), x, y);
        return {{{j.xx, j.xy}, {j.yx, j.yy}}};
    }

    void distort(
        const BrownConradyDistortion& distortion, double x, double y, double* distortedX, double* distortedY) noexcept
    {
        const auto p = kernel::detail::evaluate(kernelBrown(distortion), x, y);
        *distortedX = p.x;
        *distortedY = p.y;
    }

    Vector3 worldToCamera(const Pose& pose, const Vector3& world) noexcept
    {
        const Vector3 offset{world[0] - pose.center[0], world[1] - pose.center[1], world[2] - pose.center[2]};
        return transposeMultiply(pose.cameraToWorldRotation, offset);
    }

    Vector3 cameraToWorld(const Pose& pose, const Vector3& camera) noexcept
    {
        const Vector3 offset = multiply(pose.cameraToWorldRotation, camera);
        return {pose.center[0] + offset[0], pose.center[1] + offset[1], pose.center[2] + offset[2]};
    }

    EvaluationResult<double> signedFrameDepth(const FrameId& groundFrame,
                                              bool depthAxisFlipped,
                                              const Pose& pose,
                                              const GroundCoordinate& ground)
    {
        if (!finiteVector(ground.position))
        {
            return EvaluationResult<double>::failure(CameraErrorCode::InvalidArgument,
                                                     "ground coordinate must be finite");
        }
        if (ground.frame != groundFrame)
        {
            return EvaluationResult<double>::failure(CameraErrorCode::FrameMismatch,
                                                     "ground coordinate frame does not match the camera model");
        }
        const Vector3 camera = worldToCamera(pose, ground.position);
        const double depth = depthAxisFlipped ? -camera[2] : camera[2];
        if (!std::isfinite(depth))
        {
            return EvaluationResult<double>::failure(CameraErrorCode::InvalidArgument,
                                                     "signed camera depth must be finite");
        }
        return EvaluationResult<double>::success(depth);
    }

    CameraAcquisitionState normalizedAcquisition(CameraAcquisitionState acquisition, const Vector3& signs)
    {
        // The axis change is a proper rotation, so both local vectors change basis together.
        for (std::size_t i = 0; i < 3; ++i)
        {
            acquisition.rollingShutter.translation[i] *= signs[i];
            acquisition.rollingShutter.rotationVector[i] *= signs[i];
        }
        return acquisition;
    }

    RotationMatrix normalizedCameraToWorldRotation(const RotationMatrix& cameraToWorld,
                                                   const std::array<double, 3>& axisSigns) noexcept
    {
        RotationMatrix normalized{};
        for (int row = 0; row < 3; ++row)
        {
            for (int column = 0; column < 3; ++column)
            {
                const std::size_t index = static_cast<std::size_t>(row * 3 + column);
                normalized[index] = cameraToWorld[index] * axisSigns[static_cast<std::size_t>(column)];
            }
        }
        return normalized;
    }

    EvaluationResult<NormalizedCoordinate> invertBrown(const FrameIntrinsics& intrinsics,
                                                        const BrownConradyDistortion& distortion,
                                                        const NormalizedCoordinate& initial,
                                                        const ImageCoordinate& image,
                                                        const EvaluationOptions& options)
    {
        auto [x, y] = initial;
        const auto brown = kernelBrown(distortion);
        double achieved_precision = 0.0;
        for (int iteration = 0; iteration < options.maximumIterations; ++iteration)
        {
            const auto [distorted_x, distorted_y] = kernel::detail::evaluate(brown, x, y);
            const ImageCoordinate current = pixelFromPlane(intrinsics, distorted_x, distorted_y);
            const double residual_sample = current.sample - image.sample;
            const double residual_line = current.line - image.line;
            achieved_precision = std::max(std::abs(residual_sample), std::abs(residual_line));
            // Aim for sub-nanopixel round trips on the physical path. Honour a smaller
            // iteration budget once the caller's requested accuracy is met.
            if (achieved_precision <= options.desiredPrecisionPixels &&
                (distortion.direction == DistortionDirection::IdealToObserved ||
                 achieved_precision <= 1.0e-12 || iteration + 1 == options.maximumIterations))
            {
                return EvaluationResult<NormalizedCoordinate>::success({x, y}, achieved_precision);
            }

            const auto [j00, j01, j10, j11] = kernel::detail::derivative(brown, x, y);
            const double determinant = j00 * j11 - j01 * j10;
            if (!std::isfinite(determinant) || std::abs(determinant) < 1.0e-15)
            {
                return EvaluationResult<NormalizedCoordinate>::failure(
                    CameraErrorCode::NonConvergence, "frame distortion inverse has a singular Jacobian");
            }
            const double dx = distorted_x - initial[0];
            const double dy = distorted_y - initial[1];
            x -= (j11 * dx - j01 * dy) / determinant;
            y -= (-j10 * dx + j00 * dy) / determinant;
            if (!std::isfinite(x) || !std::isfinite(y))
            {
                return EvaluationResult<NormalizedCoordinate>::failure(
                    CameraErrorCode::NonConvergence, "frame distortion inverse produced a non-finite iterate");
            }
        }
        return EvaluationResult<NormalizedCoordinate>::failure(
            CameraErrorCode::NonConvergence, "frame distortion inverse did not reach the requested pixel precision");
    }

    EvaluationResult<NormalizedCoordinate>
    undistort(const FramePinholeDefinition& definition, const ImageCoordinate& image, const EvaluationOptions& options)
    {
        return undistort(definition.intrinsics(),
                         definition.distortion(),
                         definition.projectionModel(),
                         definition.principalPointDecomposition(),
                         image,
                         options);
    }

    EvaluationResult<NormalizedCoordinate>
    undistort(const FrameIntrinsics& intrinsics,
              const BrownConradyDistortion& distortion,
              FrameProjectionModel projectionModel,
              const std::optional<PrincipalPointDecomposition>& principalPointDecomposition,
              const ImageCoordinate& image,
              const EvaluationOptions& options,
              double radialLimit)
    {
        if (!validOptions(options) || !finiteImage(image))
        {
            return EvaluationResult<NormalizedCoordinate>::failure(
                CameraErrorCode::InvalidArgument,
                "image coordinate and evaluation options must be finite and positive");
        }
        const NormalizedCoordinate initial = planeFromPixel(intrinsics, principalPointDecomposition, image);
        if (!usesBrownDistortion(projectionModel))
        {
            return EvaluationResult<NormalizedCoordinate>::success(initial, 0.0);
        }

        double x = initial[0];
        double y = initial[1];
        if (distortion.direction == DistortionDirection::ObservedToIdeal)
        {
            double ideal_x, ideal_y;
            distort(distortion, x, y, &ideal_x, &ideal_y);
            if (!std::isfinite(ideal_x) || !std::isfinite(ideal_y))
                return EvaluationResult<NormalizedCoordinate>::failure(
                    CameraErrorCode::OutsideModelDomain, "non-finite corrected image coordinate");
            return EvaluationResult<NormalizedCoordinate>::success({ideal_x, ideal_y}, 0.0);
        }
        if (distortion.affineX == 0.0 && distortion.affineY == 0.0 &&
            distortion.radialK1 == 0.0 && distortion.radialK2 == 0.0 && distortion.radialK3 == 0.0 &&
            distortion.radialK4 == 0.0 && distortion.tangentialP1 == 0.0 && distortion.tangentialP2 == 0.0 &&
            distortion.tangentialP3 == 0.0 && distortion.tangentialP4 == 0.0)
        {
            return EvaluationResult<NormalizedCoordinate>::success({x, y}, 0.0);
        }
        if (radialLimit > 0.0)
        {
            const double coefficients[] = {
                distortion.radialK1, distortion.radialK2, distortion.radialK3, distortion.radialK4};
            const double radius = std::hypot(x, y);
            const auto angle = invertRadialOnBranch(coefficients, std::size(coefficients), radius, radialLimit);
            if (!angle)
            {
                return EvaluationResult<NormalizedCoordinate>::failure(
                    CameraErrorCode::OutsideModelDomain, "pixel lies outside the increasing fisheye distortion branch");
            }
            if (radius > 0.0)
            {
                x = (x / radius) * *angle;
                y = (y / radius) * *angle;
            }
            double distorted_x = 0.0;
            double distorted_y = 0.0;
            distort(distortion, x, y, &distorted_x, &distorted_y);
            const auto pixel = pixelFromPlane(intrinsics, distorted_x, distorted_y);
            const double achieved_precision =
                std::max(std::abs(pixel.sample - image.sample), std::abs(pixel.line - image.line));
            if (!std::isfinite(achieved_precision) || achieved_precision > options.desiredPrecisionPixels)
            {
                return EvaluationResult<NormalizedCoordinate>::failure(
                    CameraErrorCode::NonConvergence, "fisheye distortion inverse could not reach the requested precision");
            }
            return EvaluationResult<NormalizedCoordinate>::success({x, y}, achieved_precision);
        }

        return invertBrown(intrinsics, distortion, initial, image, options);
    }

    EvaluationResult<Projection> projectFrame(const FrameId& groundFrame,
                                              const ImageSize& imageSize,
                                              const std::optional<TimeReference>& captureTime,
                                              const FrameIntrinsics& intrinsics,
                                              const BrownConradyDistortion& distortion,
                                              FrameProjectionModel projectionModel,
                                              bool depthAxisFlipped,
                                              const Pose& pose,
                                              const CameraAcquisitionState& acquisition,
                                              const GroundCoordinate& ground,
                                              const EvaluationOptions& options)
    {
        EvaluationOptions signed_options = options;
        signed_options.requireInsideImage = false;
        const auto projected = projectFrameSigned(groundFrame,
                                                  imageSize,
                                                  captureTime,
                                                  intrinsics,
                                                  distortion,
                                                  projectionModel,
                                                  depthAxisFlipped,
                                                  pose,
                                                  acquisition,
                                                  ground,
                                                  signed_options);
        if (!projected)
        {
            return projected;
        }
        if (requiresPositiveDepth(projectionModel) && !projected.value().positiveDepth)
        {
            return EvaluationResult<Projection>::failure(CameraErrorCode::OutsideModelDomain,
                                                         "ground coordinate is outside the forward projection domain");
        }
        if (options.requireInsideImage && !insideImage(projected.value().image, imageSize))
        {
            return EvaluationResult<Projection>::failure(CameraErrorCode::OutsideModelDomain,
                                                         "projected coordinate lies outside the image");
        }
        return projected;
    }

    EvaluationResult<Projection> projectFrameSigned(const FrameId& groundFrame,
                                                    const ImageSize& imageSize,
                                                    const std::optional<TimeReference>& captureTime,
                                                    const FrameIntrinsics& intrinsics,
                                                    const BrownConradyDistortion& distortion,
                                                    FrameProjectionModel projectionModel,
                                                    bool depthAxisFlipped,
                                                    const Pose& pose,
                                                    const CameraAcquisitionState& acquisition,
                                                    const GroundCoordinate& ground,
                                                    const EvaluationOptions& options)
    {
        if (!validOptions(options) || !finiteVector(ground.position))
        {
            return EvaluationResult<Projection>::failure(CameraErrorCode::InvalidArgument,
                                                         "ground coordinate and evaluation options must be valid");
        }
        if (ground.frame != groundFrame)
        {
            return EvaluationResult<Projection>::failure(CameraErrorCode::FrameMismatch,
                                                         "ground coordinate frame does not match the camera model");
        }

        const Vector3 base_camera = worldToCamera(pose, ground.position);
        Vector3 effective_camera = base_camera;
        const auto initial = projectCameraPoint(intrinsics, distortion, projectionModel, effective_camera, options);
        if (!initial)
            return EvaluationResult<Projection>::failure(initial.error());
        auto image = initial.value();
        double precision = initial.achievedPrecisionPixels();
        if (acquisition.rollingShutterMode != RollingShutterMode::Disabled && !acquisition.rollingShutter.isIdentity())
        {
            for (int iteration = 0; iteration < options.maximumIterations; ++iteration)
            {
                effective_camera =
                    applyRollingMotion(acquisition.rollingShutter, base_camera, rollingScan(image.line, imageSize));
                const auto step = projectCameraPoint(intrinsics, distortion, projectionModel, effective_camera, options);
                if (!step)
                    return EvaluationResult<Projection>::failure(step.error());
                const auto& next = step.value();
                precision = std::max({std::abs(next.sample - image.sample), std::abs(next.line - image.line),
                                      step.achievedPrecisionPixels()});
                if (precision <= options.desiredPrecisionPixels)
                {
                    break;
                }
                image = next;
            }
            if (precision > options.desiredPrecisionPixels)
            {
                return EvaluationResult<Projection>::failure(
                    CameraErrorCode::NonConvergence, "rolling-shutter projection did not reach the requested precision");
            }
        }
        if (options.requireInsideImage && !insideImage(image, imageSize))
        {
            return EvaluationResult<Projection>::failure(CameraErrorCode::OutsideModelDomain,
                                                         "projected coordinate lies outside the image");
        }
        // Depth uses the reference pose, matching signedDepth and imageToGroundAtDepth.
        const double forward_depth = depthAxisFlipped ? -base_camera[2] : base_camera[2];
        const double line_depth = depthAxisFlipped ? -effective_camera[2] : effective_camera[2];
        const bool in_front = forward_depth > 1.0e-9 && line_depth > 1.0e-9;
        return EvaluationResult<Projection>::success(
            Projection{
                image, in_front ? std::optional<double>(forward_depth) : std::nullopt, captureTime},
            precision);
    }

    EvaluationResult<Projection> projectFrameAtLine(const FrameId& groundFrame,
                                                    const ImageSize& imageSize,
                                                    const std::optional<TimeReference>& captureTime,
                                                    const FrameIntrinsics& intrinsics,
                                                    const BrownConradyDistortion& distortion,
                                                    FrameProjectionModel projectionModel,
                                                    bool depthAxisFlipped,
                                                    const Pose& pose,
                                                    const CameraAcquisitionState& acquisition,
                                                    const GroundCoordinate& ground,
                                                    double observationLine,
                                                    const EvaluationOptions& options)
    {
        if (!validOptions(options) || !std::isfinite(observationLine) || !finiteVector(ground.position))
        {
            return EvaluationResult<Projection>::failure(CameraErrorCode::InvalidArgument,
                                                         "ground coordinate, observation line and options must be valid");
        }
        if (ground.frame != groundFrame)
        {
            return EvaluationResult<Projection>::failure(CameraErrorCode::FrameMismatch,
                                                         "ground coordinate frame does not match the camera model");
        }
        const Vector3 base_camera = worldToCamera(pose, ground.position);
        Vector3 effective_camera = base_camera;
        if (acquisition.rollingShutterMode != RollingShutterMode::Disabled && !acquisition.rollingShutter.isIdentity())
        {
            effective_camera = applyRollingMotion(acquisition.rollingShutter,
                                                  effective_camera,
                                                  rollingScan(observationLine, imageSize));
        }
        const auto initial = projectCameraPoint(intrinsics, distortion, projectionModel, effective_camera, options);
        if (!initial)
            return EvaluationResult<Projection>::failure(initial.error());
        auto image = initial.value();
        if (options.requireInsideImage && !insideImage(image, imageSize))
        {
            return EvaluationResult<Projection>::failure(CameraErrorCode::OutsideModelDomain,
                                                         "projected coordinate lies outside the image");
        }
        // Depth uses the reference pose, matching signedDepth and imageToGroundAtDepth.
        const double forward_depth = depthAxisFlipped ? -base_camera[2] : base_camera[2];
        const double line_depth = depthAxisFlipped ? -effective_camera[2] : effective_camera[2];
        const bool in_front = forward_depth > 1.0e-9 && line_depth > 1.0e-9;
        if (requiresPositiveDepth(projectionModel) && !in_front)
        {
            return EvaluationResult<Projection>::failure(CameraErrorCode::OutsideModelDomain,
                                                         "ground coordinate is outside the forward projection domain");
        }
        return EvaluationResult<Projection>::success(
            Projection{image, in_front ? std::optional<double>(forward_depth) : std::nullopt, captureTime},
            initial.achievedPrecisionPixels());
    }

    EvaluationResult<ImagingLocus>
    frameImagingLocus(const FrameId& groundFrame,
                      const ImageSize& imageSize,
                      const std::optional<TimeReference>& captureTime,
                      const FrameIntrinsics& intrinsics,
                      const BrownConradyDistortion& distortion,
                      const std::optional<PrincipalPointDecomposition>& principalPointDecomposition,
                      FrameProjectionModel projectionModel,
                      bool depthAxisFlipped,
                      const Pose& pose,
                      const CameraAcquisitionState& acquisition,
                      const ImageCoordinate& image,
                      double radialLimit,
                      const EvaluationOptions& options)
    {
        if (options.requireInsideImage && (!finiteImage(image) || !insideImage(image, imageSize)))
        {
            return EvaluationResult<ImagingLocus>::failure(CameraErrorCode::OutsideModelDomain,
                                                           "image coordinate lies outside the image");
        }
        const auto adjusted_bearing = cameraBearing(
            intrinsics, distortion, principalPointDecomposition, projectionModel, depthAxisFlipped, image, radialLimit, options);
        if (!adjusted_bearing)
        {
            return EvaluationResult<ImagingLocus>::failure(adjusted_bearing.errorCode(), adjusted_bearing.message());
        }

        Vector3 local_origin{};
        Vector3 local_direction = adjusted_bearing.value();
        if (acquisition.rollingShutterMode != RollingShutterMode::Disabled && !acquisition.rollingShutter.isIdentity())
        {
            const double scan = rollingScan(image.line, imageSize);
            local_origin = {acquisition.rollingShutter.translation[0] * scan,
                            acquisition.rollingShutter.translation[1] * scan,
                            acquisition.rollingShutter.translation[2] * scan};
            const Vector3 scaled_rotation{acquisition.rollingShutter.rotationVector[0] * scan,
                                          acquisition.rollingShutter.rotationVector[1] * scan,
                                          acquisition.rollingShutter.rotationVector[2] * scan};
            local_direction = transposeMultiply(rodrigues(scaled_rotation), local_direction);
        }
        const Vector3 world_origin = cameraToWorld(pose, local_origin);
        Vector3 world_direction = multiply(pose.cameraToWorldRotation, local_direction);
        const double norm_squared = world_direction[0] * world_direction[0] + world_direction[1] * world_direction[1] +
                                    world_direction[2] * world_direction[2];
        if (!std::isfinite(norm_squared) || norm_squared <= MinimumDirectionNorm)
        {
            return EvaluationResult<ImagingLocus>::failure(CameraErrorCode::OutsideModelDomain,
                                                           "camera ray has invalid direction");
        }
        const double inverse_norm = 1.0 / std::sqrt(norm_squared);
        for (double& value : world_direction)
        {
            value *= inverse_norm;
        }
        ImagingLocus locus{GroundCoordinate{groundFrame, world_origin}, world_direction, captureTime};
        return EvaluationResult<ImagingLocus>::success(std::move(locus), adjusted_bearing.achievedPrecisionPixels());
    }

    EvaluationResult<GroundCoordinate>
    frameGroundAtDepth(const FrameId& groundFrame,
                       const ImageSize& imageSize,
                       const FrameIntrinsics& intrinsics,
                       const BrownConradyDistortion& distortion,
                       const std::optional<PrincipalPointDecomposition>& principalPointDecomposition,
                       FrameProjectionModel projectionModel,
                       bool depthAxisFlipped,
                       const Pose& pose,
                       const CameraAcquisitionState& acquisition,
                       const ImageCoordinate& image,
                       double positiveDepth,
                       double radialLimit,
                       const EvaluationOptions& options)
    {
        if (!std::isfinite(positiveDepth) || positiveDepth <= 0.0)
        {
            return EvaluationResult<GroundCoordinate>::failure(CameraErrorCode::InvalidArgument,
                                                               "positive depth must be finite and greater than zero");
        }
        const auto locus = frameImagingLocus(groundFrame,
                                             imageSize,
                                             std::nullopt,
                                             intrinsics,
                                             distortion,
                                             principalPointDecomposition,
                                             projectionModel,
                                             depthAxisFlipped,
                                             pose,
                                             acquisition,
                                             image,
                                             radialLimit,
                                             options);
        if (!locus)
        {
            return EvaluationResult<GroundCoordinate>::failure(locus.errorCode(), locus.message());
        }
        const Vector3 local_origin = worldToCamera(pose, locus.value().origin.position);
        const Vector3 local_direction = transposeMultiply(pose.cameraToWorldRotation, locus.value().direction);
        const double target_z = depthAxisFlipped ? -positiveDepth : positiveDepth;
        if (!std::isfinite(local_direction[2]) || std::abs(local_direction[2]) < 1.0e-15)
        {
            return EvaluationResult<GroundCoordinate>::failure(CameraErrorCode::OutsideModelDomain,
                                                               "camera ray is parallel to the requested depth plane");
        }
        const double distance = (target_z - local_origin[2]) / local_direction[2];
        if (!std::isfinite(distance) || distance <= 0.0)
        {
            return EvaluationResult<GroundCoordinate>::failure(CameraErrorCode::OutsideModelDomain,
                                                               "requested positive depth lies behind the camera ray");
        }
        GroundCoordinate ground{groundFrame,
                                {locus.value().origin.position[0] + distance * locus.value().direction[0],
                                 locus.value().origin.position[1] + distance * locus.value().direction[1],
                                 locus.value().origin.position[2] + distance * locus.value().direction[2]}};
        return EvaluationResult<GroundCoordinate>::success(std::move(ground), locus.achievedPrecisionPixels());
    }

} // namespace placamera::internal
