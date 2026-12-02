#include "placamera/colmap.h"

#include "../internal/plamatrix_rotation.h"
#include "../internal/radial_polynomial.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace placamera
{
    namespace internal
    {
        enum class ColmapModel
        {
            SimplePinhole,
            Pinhole,
            SkewedPinhole,
            SimpleRadial,
            Radial,
            OpenCv,
            FullOpenCv,
            Fov,
            SimpleDivision,
            Division,
            Eucm,
            SimpleFisheye,
            Fisheye,
            SimpleRadialFisheye,
            RadialFisheye,
            OpenCvFisheye,
            ThinPrismFisheye,
            RadTanThinPrismFisheye,
        };
    }

    namespace
    {
        using Model = internal::ColmapModel;
        using Point = std::array<double, 2>;
        using internal::radialPolynomial;

        constexpr double HalfPi = std::numbers::pi / 2.0;
        constexpr double NotFinite = std::numeric_limits<double>::quiet_NaN();
        constexpr Point InvalidPoint = {NotFinite, NotFinite};

        struct ModelSpec
        {
            std::string_view name;
            Model model;
            std::size_t parameterCount;
            bool sharedFocal;
        };

        constexpr ModelSpec Models[] = {
            {"SIMPLE_PINHOLE", Model::SimplePinhole, 3, true},
            {"PINHOLE", Model::Pinhole, 4, false},
            {"SKEWED_PINHOLE", Model::SkewedPinhole, 5, false},
            {"SIMPLE_RADIAL", Model::SimpleRadial, 4, true},
            {"RADIAL", Model::Radial, 5, true},
            {"OPENCV", Model::OpenCv, 8, false},
            {"FULL_OPENCV", Model::FullOpenCv, 12, false},
            {"FOV", Model::Fov, 5, false},
            {"SIMPLE_DIVISION", Model::SimpleDivision, 4, true},
            {"DIVISION", Model::Division, 5, false},
            {"EUCM", Model::Eucm, 6, false},
            {"SIMPLE_FISHEYE", Model::SimpleFisheye, 3, true},
            {"FISHEYE", Model::Fisheye, 4, false},
            {"SIMPLE_RADIAL_FISHEYE", Model::SimpleRadialFisheye, 4, true},
            {"RADIAL_FISHEYE", Model::RadialFisheye, 5, true},
            {"OPENCV_FISHEYE", Model::OpenCvFisheye, 8, false},
            {"THIN_PRISM_FISHEYE", Model::ThinPrismFisheye, 12, false},
            {"RAD_TAN_THIN_PRISM_FISHEYE", Model::RadTanThinPrismFisheye, 16, false},
        };

        const ModelSpec* modelSpec(std::string_view name) noexcept
        {
            for (const auto& spec : Models)
            {
                if (spec.name == name)
                {
                    return &spec;
                }
            }
            return nullptr;
        }

        bool isFisheye(Model model) noexcept
        {
            return model == Model::SimpleFisheye || model == Model::Fisheye || model == Model::SimpleRadialFisheye ||
                   model == Model::RadialFisheye || model == Model::OpenCvFisheye || model == Model::ThinPrismFisheye ||
                   model == Model::RadTanThinPrismFisheye;
        }

        bool isFinite(const Point& point) noexcept
        {
            return std::isfinite(point[0]) && std::isfinite(point[1]);
        }

        Point tangentialOffset(double x, double y, double radiusSquared, double p1, double p2) noexcept
        {
            return {2.0 * p1 * x * y + p2 * (radiusSquared + 2.0 * x * x),
                    2.0 * p2 * x * y + p1 * (radiusSquared + 2.0 * y * y)};
        }

        // The fisheye input here is the equidistant plane (theta times the unit azimuth).
        // For perspective radial and OpenCV lenses, it is the X/Z, Y/Z plane.
        Point distortPoint(Model model, const double* parameters, double x, double y) noexcept
        {
            const double r2 = x * x + y * y;
            switch (model)
            {
                case Model::SimpleRadial:
                case Model::SimpleRadialFisheye:
                {
                    const double scale = 1.0 + parameters[3] * r2;
                    return {x * scale, y * scale};
                }
                case Model::Radial:
                case Model::RadialFisheye:
                {
                    const double scale = radialPolynomial(parameters + 3, 2, r2);
                    return {x * scale, y * scale};
                }
                case Model::OpenCv:
                case Model::FullOpenCv:
                {
                    double scale = radialPolynomial(parameters + 4, 2, r2);
                    if (model == Model::FullOpenCv)
                    {
                        const double denominator = radialPolynomial(parameters + 9, 3, r2);
                        if (denominator == 0.0)
                        {
                            return InvalidPoint;
                        }
                        scale = (scale + parameters[8] * r2 * r2 * r2) / denominator;
                    }
                    const auto offset = tangentialOffset(x, y, r2, parameters[6], parameters[7]);
                    return {x * scale + offset[0], y * scale + offset[1]};
                }
                case Model::OpenCvFisheye:
                {
                    const double scale = radialPolynomial(parameters + 4, 4, r2);
                    return {x * scale, y * scale};
                }
                case Model::ThinPrismFisheye:
                {
                    const double coefficients[] = {parameters[4], parameters[5], parameters[8], parameters[9]};
                    const double scale = radialPolynomial(coefficients, 4, r2);
                    const auto offset = tangentialOffset(x, y, r2, parameters[6], parameters[7]);
                    return {x * scale + offset[0] + parameters[10] * r2,
                            y * scale + offset[1] + parameters[11] * r2};
                }
                case Model::RadTanThinPrismFisheye:
                {
                    // COLMAP's Fisheye624 applies the radial polynomial before tangential and prism terms.
                    const double scale = radialPolynomial(parameters + 4, 6, r2);
                    const double u = x * scale;
                    const double v = y * scale;
                    const double radial_r2 = u * u + v * v;
                    const double radial_r4 = radial_r2 * radial_r2;
                    const auto offset = tangentialOffset(u, v, radial_r2, parameters[11], parameters[10]);
                    return {u + offset[0] + parameters[12] * radial_r2 + parameters[13] * radial_r4,
                            v + offset[1] + parameters[14] * radial_r2 + parameters[15] * radial_r4};
                }
                default:
                    return {x, y};
            }
        }

        Point projectDivision(double k, const Vector3& ray) noexcept
        {
            const auto [x, y, depth] = ray;
            const double radius = std::hypot(x, y);
            if (k == 0.0 || radius == 0.0)
            {
                return depth > 0.0 ? Point{x / depth, y / depth} : InvalidPoint;
            }

            const double root = 2.0 * std::sqrt(std::abs(k)) * radius;
            double distorted_radius = 0.0;
            if (k > 0.0)
            {
                constexpr double RelativeTolerance = 8.0 * std::numeric_limits<double>::epsilon();
                if (depth <= 0.0 || root > depth * (1.0 + RelativeTolerance))
                {
                    return InvalidPoint;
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

        double fovSlope(double omega) noexcept
        {
            // The exact limit prevents underflow in omega / 2 for subnormal coefficients.
            return omega < 1.0e-8 ? 1.0 : 2.0 * std::tan(omega * 0.5) / omega;
        }

        Point projectPoint(Model model, const double* parameters, const Vector3& ray) noexcept
        {
            const auto [x, y, depth] = ray;
            if (model == Model::SimpleDivision || model == Model::Division)
            {
                return projectDivision(parameters[model == Model::SimpleDivision ? 3 : 4], ray);
            }
            if (depth <= 0.0)
            {
                return InvalidPoint;
            }
            if (model == Model::Fov)
            {
                const double omega = std::abs(parameters[4]);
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
            if (model == Model::Eucm)
            {
                const double alpha = parameters[4];
                const double radial = std::sqrt(parameters[5]) * std::hypot(x, y);
                const double denominator =
                    alpha == 0.0 ? depth : alpha * std::hypot(radial, depth) + (1.0 - alpha) * depth;
                return {x / denominator, y / denominator};
            }
            if (isFisheye(model))
            {
                const double radius = std::hypot(x, y);
                if (radius == 0.0)
                {
                    return {0.0, 0.0};
                }
                const double theta = std::atan2(radius, depth);
                return distortPoint(model, parameters, (x / radius) * theta, (y / radius) * theta);
            }
            return distortPoint(model, parameters, x / depth, y / depth);
        }

        Point rasterPoint(const FrameIntrinsics& intrinsics, const Point& point) noexcept
        {
            return {intrinsics.focalX * point[0] + intrinsics.skew * point[1] + intrinsics.principalX,
                    intrinsics.focalY * point[1] + intrinsics.principalY};
        }

        std::optional<Point>
        undistortRadialFisheye(Model model, const double* parameters, const Point& target) noexcept
        {
            const double radius = std::hypot(target[0], target[1]);
            if (radius == 0.0)
            {
                return target;
            }
            const double* coefficients = parameters + (model == Model::OpenCvFisheye ? 4 : 3);
            const std::size_t count =
                model == Model::OpenCvFisheye ? 4 : (model == Model::RadialFisheye ? 2 : 1);
            const auto angle = internal::invertBoundedRadial(coefficients, count, radius, HalfPi);
            if (!angle)
            {
                return std::nullopt;
            }
            return Point{(target[0] / radius) * *angle, (target[1] / radius) * *angle};
        }

        bool onAxisConnectedRationalBranch(const double* coefficients, const Point& point) noexcept
        {
            const double radius_squared = point[0] * point[0] + point[1] * point[1];
            if (!std::isfinite(radius_squared) || !(radialPolynomial(coefficients, 3, radius_squared) > 0.0))
            {
                return false;
            }
            // The denominator starts at one. A nonpositive extremum means a pole separates the candidate from it.
            const auto positive_at_extremum = [&](double position)
            {
                return !(position > 0.0 && position < radius_squared) ||
                       radialPolynomial(coefficients, 3, position) > 0.0;
            };
            const double scale =
                std::max({std::abs(coefficients[0]), std::abs(coefficients[1]), std::abs(coefficients[2])});
            const double a = 3.0 * (coefficients[2] / scale);
            const double b = 2.0 * (coefficients[1] / scale);
            const double c = coefficients[0] / scale;
            if (a == 0.0)
            {
                return b == 0.0 || positive_at_extremum(-c / b);
            }
            const double discriminant = b * b - 4.0 * a * c;
            if (discriminant < 0.0)
            {
                return true;
            }
            const double q = -0.5 * (b + std::copysign(std::sqrt(discriminant), b));
            return q == 0.0 || (positive_at_extremum(q / a) && positive_at_extremum(c / q));
        }

        std::optional<Point>
        undistortPoint(Model model, const double* parameters, const Point& target) noexcept
        {
            const double tolerance = 1.0e-13 * std::max({1.0, std::abs(target[0]), std::abs(target[1])});
            const auto residual = [&](const Point& point) {
                return std::hypot(point[0] - target[0], point[1] - target[1]);
            };

            const bool rational = model == Model::FullOpenCv &&
                                  (parameters[9] != 0.0 || parameters[10] != 0.0 || parameters[11] != 0.0);
            Point estimate = rational ? Point{} : target;
            for (int iteration = 0; iteration < 50; ++iteration)
            {
                const auto [x, y] = estimate;
                const Point projected = distortPoint(model, parameters, x, y);
                const double error = residual(projected);
                if (error <= tolerance)
                {
                    return estimate;
                }
                if (!std::isfinite(error))
                {
                    break;
                }

                const double hx = 1.0e-6 * std::max(1.0, std::abs(x));
                const double hy = 1.0e-6 * std::max(1.0, std::abs(y));
                const Point x_plus = distortPoint(model, parameters, x + hx, y);
                const Point x_minus = distortPoint(model, parameters, x - hx, y);
                const Point y_plus = distortPoint(model, parameters, x, y + hy);
                const Point y_minus = distortPoint(model, parameters, x, y - hy);
                const double a = (x_plus[0] - x_minus[0]) / (2.0 * hx);
                const double b = (y_plus[0] - y_minus[0]) / (2.0 * hy);
                const double c = (x_plus[1] - x_minus[1]) / (2.0 * hx);
                const double d = (y_plus[1] - y_minus[1]) / (2.0 * hy);
                const double determinant = a * d - b * c;
                if (!std::isfinite(determinant) || std::abs(determinant) < 1.0e-14)
                {
                    break;
                }

                const double dx = projected[0] - target[0];
                const double dy = projected[1] - target[1];
                const double step_x = (d * dx - b * dy) / determinant;
                const double step_y = (a * dy - c * dx) / determinant;

                bool improved = false;
                for (double scale = 1.0; scale >= 1.0 / 1024.0; scale *= 0.5)
                {
                    const Point trial = {x - scale * step_x, y - scale * step_y};
                    if (rational && !onAxisConnectedRationalBranch(parameters + 9, trial))
                    {
                        continue;
                    }
                    const double trial_error = residual(distortPoint(model, parameters, trial[0], trial[1]));
                    if (trial_error <= tolerance)
                    {
                        return trial;
                    }
                    if (trial_error < error)
                    {
                        estimate = trial;
                        improved = true;
                        break;
                    }
                }
                if (!improved)
                {
                    break;
                }
            }
            return std::nullopt;
        }

        std::optional<Vector3> liftFisheye(const Point& point) noexcept
        {
            const auto [u, v] = point;
            const double theta = std::hypot(u, v);
            if (theta >= HalfPi)
            {
                return std::nullopt;
            }
            const double scale = theta > 0.0 ? std::sin(theta) / theta : 1.0;
            return Vector3{u * scale, v * scale, std::cos(theta)};
        }

        std::optional<Vector3> liftFov(double omega, const Point& point) noexcept
        {
            const auto [x, y] = point;
            omega = std::abs(omega);
            if (omega == 0.0)
            {
                return Vector3{x, y, 1.0};
            }
            const double angle = omega * std::hypot(x, y);
            if (angle >= HalfPi)
            {
                return std::nullopt;
            }
            const double factor = (angle > 0.0 ? std::tan(angle) / angle : 1.0) / fovSlope(omega);
            return Vector3{x * factor, y * factor, 1.0};
        }

        std::optional<Vector3> liftDivision(double k, const Point& point) noexcept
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

        std::optional<Vector3> liftEucm(double alpha, double beta, const Point& point) noexcept
        {
            if (alpha == 0.0)
            {
                return Vector3{point[0], point[1], 1.0};
            }
            const double radial = std::sqrt(beta) * std::hypot(point[0], point[1]);
            const double radial_squared = radial * radial;
            const double gamma = 1.0 - alpha;
            const double radicand = 1.0 - (alpha - gamma) * radial_squared;
            if (radicand < 0.0)
            {
                return std::nullopt;
            }
            const double denominator = alpha * std::sqrt(radicand) + gamma;
            if (!(denominator > 0.0))
            {
                return std::nullopt;
            }
            const double depth = (1.0 - alpha * alpha * radial_squared) / denominator;
            if (!(depth > 0.0))
            {
                return std::nullopt;
            }
            return Vector3{point[0], point[1], depth};
        }

        std::optional<Vector3> scaleDirection(const Vector3& direction) noexcept
        {
            const auto [x, y, z] = direction;
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
            {
                return std::nullopt;
            }
            const double scale = std::max({std::abs(x), std::abs(y), std::abs(z)});
            if (scale == 0.0)
            {
                return std::nullopt;
            }
            return Vector3{x / scale, y / scale, z / scale};
        }

        Result<Point> checkedProjection(Point pixel)
        {
            if (!isFinite(pixel))
            {
                return Result<Point>::failure(CameraErrorCode::OutsideModelDomain,
                                               "camera ray lies outside the COLMAP projection domain");
            }
            return Result<Point>::success(pixel);
        }

        RotationMatrix rotationFromColmapQuaternion(double qw, double qx, double qy, double qz)
        {
            const double norm = std::hypot(std::hypot(qw, qx), std::hypot(qy, qz));
            if (!(norm > 0.0) || !std::isfinite(norm))
            {
                throw std::invalid_argument("COLMAP images.txt contains an invalid quaternion");
            }
            return internal::rotationFromQuaternion(internal::quaternionFromScalarFirst({qw, qx, qy, qz}));
        }
    } // namespace

    bool isSupportedColmapCamera(const ColmapCamera& camera) noexcept
    {
        const auto* spec = modelSpec(camera.model);
        return spec != nullptr && camera.width > 0 && camera.height > 0 &&
               spec->parameterCount == camera.parameters.size() &&
               std::all_of(camera.parameters.begin(),
                           camera.parameters.end(),
                           [](double value) { return std::isfinite(value); });
    }

    Result<ColmapCamera> parseColmapCameraLine(std::string_view line)
    {
        std::istringstream input{std::string(line)};
        ColmapCamera camera;
        if (!(input >> camera.cameraId >> camera.model >> camera.width >> camera.height))
        {
            return Result<ColmapCamera>::failure(
                CameraErrorCode::ParseFailure, "malformed COLMAP cameras.txt row", "COLMAP cameras.txt");
        }
        double parameter = 0.0;
        while (!input.eof() && input >> std::ws && !input.eof() && input >> parameter)
        {
            camera.parameters.push_back(parameter);
        }
        if (input.fail() || !isSupportedColmapCamera(camera))
        {
            return Result<ColmapCamera>::failure(CameraErrorCode::UnsupportedModel,
                                                 "unsupported or malformed COLMAP camera model: " + camera.model,
                                                 "COLMAP cameras.txt");
        }
        return Result<ColmapCamera>::success(std::move(camera));
    }

    Result<ColmapImage> parseColmapImageLine(std::string_view line, FrameId worldFrame)
    {
        std::istringstream input{std::string(line)};
        int image_id = 0;
        int camera_id = 0;
        double qw = 0.0, qx = 0.0, qy = 0.0, qz = 0.0;
        Vector3 translation{};
        if (!(input >> image_id >> qw >> qx >> qy >> qz >> translation[0] >> translation[1] >> translation[2] >>
              camera_id))
        {
            return Result<ColmapImage>::failure(
                CameraErrorCode::ParseFailure, "malformed COLMAP images.txt header", "COLMAP images.txt");
        }
        std::string image_name;
        std::getline(input >> std::ws, image_name);
        while (!image_name.empty() && std::isspace(static_cast<unsigned char>(image_name.back())) != 0)
        {
            image_name.pop_back();
        }
        if (image_name.empty())
        {
            return Result<ColmapImage>::failure(CameraErrorCode::ParseFailure,
                                                "COLMAP images.txt header is missing an image name",
                                                "COLMAP images.txt");
        }

        try
        {
            const auto camera_to_world = internal::transposeArray(rotationFromColmapQuaternion(qw, qx, qy, qz));
            Vector3 center{};
            for (int row = 0; row < 3; ++row)
            {
                center[static_cast<std::size_t>(row)] =
                    -(camera_to_world[static_cast<std::size_t>(3 * row)] * translation[0] +
                      camera_to_world[static_cast<std::size_t>(3 * row + 1)] * translation[1] +
                      camera_to_world[static_cast<std::size_t>(3 * row + 2)] * translation[2]);
            }
            return Result<ColmapImage>::success({image_id,
                                                 camera_id,
                                                 std::move(image_name),
                                                 Pose::create(std::move(worldFrame), center, camera_to_world)});
        }
        catch (const CameraValidationError& error)
        {
            return Result<ColmapImage>::failure(error.code(), error.what(), "COLMAP images.txt");
        }
        catch (const std::exception& error)
        {
            return Result<ColmapImage>::failure(CameraErrorCode::ParseFailure, error.what(), "COLMAP images.txt");
        }
    }

    Result<bool> colmapHasDistortion(const ColmapCamera& camera, double tolerance)
    {
        if (!isSupportedColmapCamera(camera))
        {
            return Result<bool>::failure(CameraErrorCode::UnsupportedModel,
                                         "unsupported or malformed COLMAP camera model: " + camera.model);
        }
        if (!std::isfinite(tolerance) || tolerance < 0.0)
        {
            return Result<bool>::failure(CameraErrorCode::InvalidArgument,
                                         "COLMAP distortion tolerance must be finite and non-negative");
        }
        const auto& spec = *modelSpec(camera.model);
        if (spec.model == Model::SkewedPinhole)
        {
            return Result<bool>::success(false);
        }
        if (spec.model == Model::Eucm)
        {
            return Result<bool>::success(std::abs(camera.parameters[4]) > tolerance);
        }
        const auto start = camera.parameters.begin() + (spec.sharedFocal ? 3 : 4);
        return Result<bool>::success(std::any_of(start, camera.parameters.end(), [tolerance](double value) {
            return std::abs(value) > tolerance;
        }));
    }

    Result<BrownConradyDistortion> colmapBrownConradyDistortion(const ColmapCamera& camera, double tolerance)
    {
        if (!isSupportedColmapCamera(camera))
        {
            return Result<BrownConradyDistortion>::failure(
                CameraErrorCode::UnsupportedModel, "unsupported or malformed COLMAP camera model: " + camera.model);
        }
        if (!std::isfinite(tolerance) || tolerance < 0.0)
        {
            return Result<BrownConradyDistortion>::failure(
                CameraErrorCode::InvalidArgument, "COLMAP conversion tolerance must be finite and non-negative");
        }

        const auto& params = camera.parameters;
        BrownConradyDistortion distortion;
        if (camera.model == "SIMPLE_PINHOLE" || camera.model == "PINHOLE" || camera.model == "SKEWED_PINHOLE")
        {
            return Result<BrownConradyDistortion>::success(distortion);
        }
        if (camera.model == "SIMPLE_RADIAL")
        {
            distortion.radialK1 = params[3];
            return Result<BrownConradyDistortion>::success(distortion);
        }
        if (camera.model == "RADIAL")
        {
            distortion.radialK1 = params[3];
            distortion.radialK2 = params[4];
            return Result<BrownConradyDistortion>::success(distortion);
        }
        if (camera.model == "OPENCV")
        {
            distortion.radialK1 = params[4];
            distortion.radialK2 = params[5];
            distortion.tangentialP1 = params[6];
            distortion.tangentialP2 = params[7];
            return Result<BrownConradyDistortion>::success(distortion);
        }
        if (camera.model == "FULL_OPENCV")
        {
            if (std::abs(params[9]) > tolerance || std::abs(params[10]) > tolerance || std::abs(params[11]) > tolerance)
            {
                return Result<BrownConradyDistortion>::failure(
                    CameraErrorCode::UnsupportedModel,
                    "COLMAP FULL_OPENCV rational denominator cannot be represented exactly by Brown-Conrady");
            }
            distortion.radialK1 = params[4];
            distortion.radialK2 = params[5];
            distortion.radialK3 = params[8];
            distortion.tangentialP1 = params[6];
            distortion.tangentialP2 = params[7];
            return Result<BrownConradyDistortion>::success(distortion);
        }
        return Result<BrownConradyDistortion>::failure(CameraErrorCode::UnsupportedModel,
                                                       "COLMAP model " + camera.model +
                                                           " cannot be represented exactly by Brown-Conrady");
    }

    Result<FrameIntrinsics> colmapRasterIntrinsics(const ColmapCamera& camera)
    {
        if (!isSupportedColmapCamera(camera))
        {
            return Result<FrameIntrinsics>::failure(CameraErrorCode::UnsupportedModel,
                                                    "unsupported or malformed COLMAP camera model: " + camera.model);
        }
        const auto& params = camera.parameters;
        const auto& spec = *modelSpec(camera.model);
        FrameIntrinsics intrinsics;
        if (spec.sharedFocal)
        {
            intrinsics = {params[0], params[0], params[1] - 0.5, params[2] - 0.5};
        }
        else
        {
            intrinsics = {params[0], params[1], params[2] - 0.5, params[3] - 0.5};
        }
        if (intrinsics.focalX <= 0.0 || intrinsics.focalY <= 0.0)
        {
            return Result<FrameIntrinsics>::failure(CameraErrorCode::InvalidIntrinsics,
                                                     "COLMAP focal lengths must be positive");
        }
        if (spec.model == Model::SkewedPinhole)
        {
            intrinsics.skew = params[4];
        }
        return Result<FrameIntrinsics>::success(intrinsics);
    }

    Result<ColmapProjector> ColmapProjector::create(ColmapCamera camera)
    {
        auto intrinsics = colmapRasterIntrinsics(camera);
        if (!intrinsics)
        {
            return Result<ColmapProjector>::failure(intrinsics.error());
        }
        const auto model = modelSpec(camera.model)->model;
        const auto& parameters = camera.parameters;
        if (model == Model::Fov && std::abs(parameters[4]) >= std::numbers::pi)
        {
            return Result<ColmapProjector>::failure(CameraErrorCode::InvalidDistortion,
                                                     "COLMAP FOV requires |omega| < pi");
        }
        if (model == Model::Eucm && (parameters[4] < 0.0 || parameters[4] > 1.0 || parameters[5] <= 0.0))
        {
            return Result<ColmapProjector>::failure(CameraErrorCode::InvalidDistortion,
                                                     "COLMAP EUCM requires alpha in [0, 1] and positive beta");
        }
        return Result<ColmapProjector>::success(ColmapProjector(std::move(camera), intrinsics.takeValue(), model));
    }

    ColmapProjector::ColmapProjector(ColmapCamera camera, FrameIntrinsics intrinsics, internal::ColmapModel model)
        : _camera(std::move(camera)), _intrinsics(intrinsics), _model(model)
    {
    }

    const FrameIntrinsics& ColmapProjector::rasterIntrinsics() const noexcept
    {
        return _intrinsics;
    }

    std::array<double, 2> ColmapProjector::project(double x, double y) const noexcept
    {
        return rasterPoint(_intrinsics, projectPoint(_model, _camera.parameters.data(), {x, y, 1.0}));
    }

    Result<std::array<double, 2>> ColmapProjector::projectRay(const Vector3& direction) const
    {
        const auto scaled = scaleDirection(direction);
        if (!scaled)
        {
            return Result<Point>::failure(CameraErrorCode::InvalidArgument,
                                          "COLMAP camera ray must be finite and nonzero");
        }
        return checkedProjection(rasterPoint(_intrinsics, projectPoint(_model, _camera.parameters.data(), *scaled)));
    }

    Result<Vector3> ColmapProjector::unproject(double sample, double line) const
    {
        if (!std::isfinite(sample) || !std::isfinite(line))
        {
            return Result<Vector3>::failure(CameraErrorCode::InvalidArgument,
                                            "COLMAP raster pixel must be finite");
        }
        const double y = (line - _intrinsics.principalY) / _intrinsics.focalY;
        const double x = (sample - _intrinsics.principalX - _intrinsics.skew * y) / _intrinsics.focalX;
        const Point point = {x, y};
        const auto* parameters = _camera.parameters.data();
        std::optional<Vector3> direction;
        if (isFinite(point))
        {
            switch (_model)
            {
                case Model::Fov:
                    direction = liftFov(parameters[4], point);
                    break;
                case Model::SimpleDivision:
                case Model::Division:
                    direction = liftDivision(parameters[_model == Model::SimpleDivision ? 3 : 4], point);
                    break;
                case Model::Eucm:
                    direction = liftEucm(parameters[4], parameters[5], point);
                    break;
                case Model::SimpleRadialFisheye:
                case Model::RadialFisheye:
                case Model::OpenCvFisheye:
                    if (const auto undistorted = undistortRadialFisheye(_model, parameters, point))
                    {
                        direction = liftFisheye(*undistorted);
                    }
                    break;
                default:
                {
                    const auto undistorted = undistortPoint(_model, parameters, point);
                    if (!undistorted)
                    {
                        return Result<Vector3>::failure(CameraErrorCode::NonConvergence,
                                                        "COLMAP distortion inverse did not converge");
                    }
                    if (isFisheye(_model))
                    {
                        direction = liftFisheye(*undistorted);
                    }
                    else
                    {
                        direction = Vector3{(*undistorted)[0], (*undistorted)[1], 1.0};
                    }
                    break;
                }
            }
        }

        if (direction)
        {
            if (auto scaled = scaleDirection(*direction))
            {
                const double norm = std::hypot((*scaled)[0], (*scaled)[1], (*scaled)[2]);
                for (double& component : *scaled)
                {
                    component /= norm;
                }
                return Result<Vector3>::success(*scaled);
            }
        }
        return Result<Vector3>::failure(CameraErrorCode::OutsideModelDomain,
                                        "raster pixel lies outside the COLMAP inverse projection domain");
    }

    Result<std::array<double, 2>> projectColmapNormalized(const ColmapCamera& camera, double x, double y)
    {
        if (!std::isfinite(x) || !std::isfinite(y))
        {
            return Result<std::array<double, 2>>::failure(CameraErrorCode::InvalidArgument,
                                                          "COLMAP normalized coordinates must be finite");
        }
        auto projector = ColmapProjector::create(camera);
        if (!projector)
        {
            return Result<std::array<double, 2>>::failure(projector.error());
        }
        return checkedProjection(projector.value().project(x, y));
    }

    Result<Vector3> unprojectColmapPixel(const ColmapCamera& camera, double sample, double line)
    {
        auto projector = ColmapProjector::create(camera);
        if (!projector)
        {
            return Result<Vector3>::failure(projector.error());
        }
        return projector.value().unproject(sample, line);
    }

} // namespace placamera
