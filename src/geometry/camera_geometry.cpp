#include "plasfm/geometry/camera_geometry.hpp"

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

} // namespace plasfm::geometry
