#pragma once

#include <placamera/frame_numeric_state.h>
#include <placamera/model.h>

#include <array>
#include <optional>
#include <string>

namespace plasfm::geometry
{

enum class Status
{
    Success,
    InvalidInput,
    UnsupportedCameraModel,
    EvaluationFailed,
};

template <typename T> struct Evaluation
{
    Status status = Status::EvaluationFailed;
    std::optional<T> value;
    std::string message;

    bool succeeded() const noexcept
    {
        return status == Status::Success && value.has_value();
    }
};

using ProjectionResult = Evaluation<placamera::Projection>;
using RayResult = Evaluation<placamera::ImagingLocus>;
using TriangulationResult = Evaluation<placamera::FramePairIntersection>;
using PointProjectionJacobian = std::array<std::array<double, 3>, 2>;
using PointProjectionJacobianResult = Evaluation<PointProjectionJacobian>;

ProjectionResult project(const placamera::RasterModel& camera,
                         const placamera::GroundCoordinate& ground,
                         const placamera::EvaluationOptions& options = {});

RayResult imageToRay(const placamera::RasterModel& camera,
                     const placamera::ImageCoordinate& image,
                     const placamera::EvaluationOptions& options = {});

TriangulationResult triangulatePair(const placamera::RasterModel& firstCamera,
                                    const placamera::ImageCoordinate& firstImage,
                                    const placamera::RasterModel& secondCamera,
                                    const placamera::ImageCoordinate& secondImage,
                                    const placamera::EvaluationOptions& options = {});

/**
 * Analytic derivative of a perspective frame projection with respect to the
 * world point coordinates.  Non-perspective and rolling-shutter models return
 * UnsupportedCameraModel so callers can select their documented fallback.
 */
PointProjectionJacobianResult projectPointJacobian(
    const placamera::FramePinholeNumericState& camera,
    const placamera::GroundCoordinate& ground);

} // namespace plasfm::geometry
