#include "plasfm/geometry/camera_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace plasfm::geometry
{

namespace
{

template <typename T> Evaluation<T> failure(Status status, std::string message)
{
    Evaluation<T> result;
    result.status = status;
    result.message = std::move(message);
    return result;
}

template <typename T> Evaluation<T> fromCameraResult(const placamera::EvaluationResult<T>& cameraResult)
{
    if (!cameraResult)
    {
        return failure<T>(Status::EvaluationFailed, cameraResult.message());
    }
    Evaluation<T> result;
    result.status = Status::Success;
    result.value = cameraResult.value();
    return result;
}

} // namespace

ProjectionResult project(const placamera::RasterModel& camera,
                         const placamera::GroundCoordinate& ground,
                         const placamera::EvaluationOptions& options)
{
    if (camera.groundFrame() != ground.frame)
    {
        return failure<placamera::Projection>(Status::InvalidInput,
                                               "camera and ground point use different coordinate frames");
    }
    return fromCameraResult(camera.groundToImage(ground, options));
}

RayResult imageToRay(const placamera::RasterModel& camera,
                     const placamera::ImageCoordinate& image,
                     const placamera::EvaluationOptions& options)
{
    return fromCameraResult(camera.imageToImagingLocus(image, options));
}

TriangulationResult triangulatePair(const placamera::RasterModel& firstCamera,
                                    const placamera::ImageCoordinate& firstImage,
                                    const placamera::RasterModel& secondCamera,
                                    const placamera::ImageCoordinate& secondImage,
                                    const placamera::EvaluationOptions& options)
{
    const auto* firstFrame = dynamic_cast<const placamera::FramePinholeModel*>(&firstCamera);
    const auto* secondFrame = dynamic_cast<const placamera::FramePinholeModel*>(&secondCamera);
    if (firstFrame == nullptr || secondFrame == nullptr)
    {
        return failure<placamera::FramePairIntersection>(
            Status::UnsupportedCameraModel,
            "pair triangulation currently requires two placamera frame pinhole models");
    }
    if (firstCamera.groundFrame() != secondCamera.groundFrame())
    {
        return failure<placamera::FramePairIntersection>(
            Status::InvalidInput, "camera pair uses different coordinate frames");
    }

    const auto firstState = placamera::FramePinholeNumericState::fromModel(*firstFrame);
    const auto secondState = placamera::FramePinholeNumericState::fromModel(*secondFrame);
    return fromCameraResult(placamera::FramePinholeNumericState::triangulatePair(
        firstState, firstImage, secondState, secondImage, options));
}

PointProjectionJacobianResult projectPointJacobian(
    const placamera::FramePinholeNumericState& camera,
    const placamera::GroundCoordinate& ground)
{
    if (camera.groundFrame() != ground.frame)
    {
        return failure<PointProjectionJacobian>(
            Status::InvalidInput, "camera and ground point use different coordinate frames");
    }
    if (camera.projectionModel() != placamera::FrameProjectionModel::Perspective ||
        camera.acquisition().rollingShutterMode != placamera::RollingShutterMode::Disabled ||
        !camera.acquisition().rollingShutter.isIdentity())
    {
        return failure<PointProjectionJacobian>(
            Status::UnsupportedCameraModel,
            "analytic point projection Jacobian requires a perspective frame without rolling shutter");
    }

    const auto& pose = camera.pose();
    const auto& rotation = pose.cameraToWorldRotation;
    const double offset[3]{ground.position[0] - pose.center[0],
                           ground.position[1] - pose.center[1],
                           ground.position[2] - pose.center[2]};
    const double cameraPoint[3]{rotation[0] * offset[0] + rotation[3] * offset[1] + rotation[6] * offset[2],
                                rotation[1] * offset[0] + rotation[4] * offset[1] + rotation[7] * offset[2],
                                rotation[2] * offset[0] + rotation[5] * offset[1] + rotation[8] * offset[2]};
    const double x = cameraPoint[0];
    const double y = cameraPoint[1];
    const double z = cameraPoint[2];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || std::abs(z) <= 1.0e-9)
    {
        return failure<PointProjectionJacobian>(Status::EvaluationFailed,
                                                "point is outside the perspective projection domain");
    }

    const auto& distortion = camera.distortion();
    const double x2 = x / z;
    const double y2 = y / z;
    const double radius2 = x2 * x2 + y2 * y2;
    const double radius4 = radius2 * radius2;
    const double radius6 = radius4 * radius2;
    const double radius8 = radius4 * radius4;
    const double radialDelta = distortion.radialK1 * radius2 + distortion.radialK2 * radius4 +
                               distortion.radialK3 * radius6 + distortion.radialK4 * radius8;
    const double radialDerivative = distortion.radialK1 + 2.0 * distortion.radialK2 * radius2 +
                                    3.0 * distortion.radialK3 * radius4 + 4.0 * distortion.radialK4 * radius6;
    const double drdx = 2.0 * x2 * radialDerivative;
    const double drdy = 2.0 * y2 * radialDerivative;
    double dxdx = 1.0 + radialDelta + x2 * drdx;
    double dxdy = x2 * drdy;
    double dydx = y2 * drdx;
    double dydy = 1.0 + radialDelta + y2 * drdy;
    if (distortion.tangentialConvention == placamera::BrownTangentialConvention::Metashape)
    {
        const double diagonalX = 3.0 * x2 * x2 + y2 * y2;
        const double diagonalY = 3.0 * y2 * y2 + x2 * x2;
        const double crossX = 2.0 * distortion.tangentialP2 * x2 * y2;
        const double crossY = 2.0 * distortion.tangentialP1 * x2 * y2;
        const double tangentialScale = 1.0 + distortion.tangentialP3 * radius2 +
                                       distortion.tangentialP4 * radius4;
        const double tangentialScaleX = 2.0 * x2 * (distortion.tangentialP3 +
                                                     2.0 * distortion.tangentialP4 * radius2);
        const double tangentialScaleY = 2.0 * y2 * (distortion.tangentialP3 +
                                                     2.0 * distortion.tangentialP4 * radius2);
        const double tangentialX = (distortion.tangentialP1 * diagonalX + crossX) * tangentialScale;
        const double tangentialY = (crossY + distortion.tangentialP2 * diagonalY) * tangentialScale;
        const double tangentialXdX = (6.0 * distortion.tangentialP1 * x2 +
                                      2.0 * distortion.tangentialP2 * y2) * tangentialScale +
                                     (distortion.tangentialP1 * diagonalX + crossX) * tangentialScaleX;
        const double tangentialXdY = (2.0 * distortion.tangentialP1 * y2 +
                                      2.0 * distortion.tangentialP2 * x2) * tangentialScale +
                                     (distortion.tangentialP1 * diagonalX + crossX) * tangentialScaleY;
        const double tangentialYdX = (2.0 * distortion.tangentialP1 * y2 +
                                      2.0 * distortion.tangentialP2 * x2) * tangentialScale +
                                     (crossY + distortion.tangentialP2 * diagonalY) * tangentialScaleX;
        const double tangentialYdY = (2.0 * distortion.tangentialP1 * x2 +
                                      6.0 * distortion.tangentialP2 * y2) * tangentialScale +
                                     (crossY + distortion.tangentialP2 * diagonalY) * tangentialScaleY;
        dxdx += tangentialXdX;
        dxdy += tangentialXdY;
        dydx += tangentialYdX;
        dydy += tangentialYdY;
    }
    else
    {
        dxdx += 2.0 * distortion.tangentialP1 * y2 + 6.0 * distortion.tangentialP2 * x2;
        dxdy += 2.0 * distortion.tangentialP1 * x2 + 2.0 * distortion.tangentialP2 * y2;
        dydx += 2.0 * distortion.tangentialP1 * x2 + 2.0 * distortion.tangentialP2 * y2;
        dydy += 6.0 * distortion.tangentialP1 * y2 + 2.0 * distortion.tangentialP2 * x2;
    }

    const auto& intrinsics = camera.intrinsics();
    const double pixelXx = static_cast<double>(intrinsics.uAxisSign) * intrinsics.focalX;
    const double pixelXy = static_cast<double>(intrinsics.uAxisSign) * intrinsics.skew;
    const double pixelYy = static_cast<double>(intrinsics.vAxisSign) * intrinsics.focalY;
    const double imagePlane[2][2]{{pixelXx * dxdx + pixelXy * dydx,
                                   pixelXx * dxdy + pixelXy * dydy},
                                  {pixelYy * dydx, pixelYy * dydy}};
    const double planeCamera[2][3]{{1.0 / z, 0.0, -x2 / z},
                                   {0.0, 1.0 / z, -y2 / z}};
    PointProjectionJacobianResult result;
    result.status = Status::Success;
    result.value = PointProjectionJacobian{};
    for (std::size_t output = 0; output < 2; ++output)
    {
        for (std::size_t worldAxis = 0; worldAxis < 3; ++worldAxis)
        {
            double derivative = 0.0;
            for (std::size_t cameraAxis = 0; cameraAxis < 3; ++cameraAxis)
            {
                const double planeDerivative = imagePlane[output][0] * planeCamera[0][cameraAxis] +
                                               imagePlane[output][1] * planeCamera[1][cameraAxis];
                derivative += planeDerivative * rotation[cameraAxis * 3 + worldAxis];
            }
            (*result.value)[output][worldAxis] = derivative;
        }
    }
    for (const auto& row : *result.value)
    {
        for (double value : row)
        {
            if (!std::isfinite(value))
            {
                return failure<PointProjectionJacobian>(Status::EvaluationFailed,
                                                        "analytic projection Jacobian is non-finite");
            }
        }
    }
    return result;
}

} // namespace plasfm::geometry
