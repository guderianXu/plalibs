#pragma once

#include <placamera/frame_numeric_state.h>
#include <placamera/model.h>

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

} // namespace plasfm::geometry
