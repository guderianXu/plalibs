#include "plasfm/registration/resection.hpp"

#include <plamatrix/plamatrix.h>
#include <placamera/frame_camera.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace plasfm::registration
{

namespace
{

struct NormalizedObservation
{
    EntityId trackId = 0;
    placamera::GroundCoordinate ground;
    double x = 0.0;
    double y = 0.0;
};

double determinant(const plamatrix::Matrix3d& matrix) noexcept
{
    return matrix(0, 0) * (matrix(1, 1) * matrix(2, 2) - matrix(1, 2) * matrix(2, 1)) -
           matrix(0, 1) * (matrix(1, 0) * matrix(2, 2) - matrix(1, 2) * matrix(2, 0)) +
           matrix(0, 2) * (matrix(1, 0) * matrix(2, 1) - matrix(1, 1) * matrix(2, 0));
}

double pointDistance(const placamera::ImageCoordinate& first,
                     const placamera::ImageCoordinate& second) noexcept
{
    return std::hypot(first.sample - second.sample, first.line - second.line);
}

} // namespace

ResectionResult estimateFramePose(const ImageInput& image,
                                  const std::vector<ResectionObservation>& observations,
                                  const ResectionOptions& options)
{
    ResectionResult output;
    const auto* frame = dynamic_cast<const placamera::FramePinholeModel*>(image.camera.get());
    if (frame == nullptr || frame->pinholeDefinition().projectionModel() != placamera::FrameProjectionModel::Perspective ||
        frame->pinholeDefinition().depthAxisFlipped())
    {
        output.status = Status::UnsupportedCameraModel;
        output.diagnostics.push_back({DiagnosticSeverity::Error,
                                      "unsupported_resection_camera",
                                      "deterministic resection currently requires a perspective, positive-depth FramePinholeModel"});
        return output;
    }
    if (observations.size() < options.minimumCorrespondences || options.minimumCorrespondences < 6)
    {
        output.status = Status::Failed;
        output.diagnostics.push_back({DiagnosticSeverity::Error,
                                      "insufficient_resection_correspondences",
                                      "resection requires at least six verified 3D/2D correspondences"});
        return output;
    }

    std::vector<NormalizedObservation> valid;
    valid.reserve(observations.size());
    for (const ResectionObservation& observation : observations)
    {
        if (observation.point.frame != frame->groundFrame())
        {
            continue;
        }
        const auto normalized = frame->pinholeDefinition().undistortPixel(observation.pixel);
        if (!normalized)
        {
            continue;
        }
        valid.push_back({observation.trackId,
                         observation.point,
                         normalized.value()[0],
                         normalized.value()[1]});
    }
    if (valid.size() < options.minimumCorrespondences)
    {
        output.status = Status::Failed;
        output.diagnostics.push_back({DiagnosticSeverity::Error,
                                      "invalid_resection_correspondences",
                                      "fewer than six correspondences could be expressed in the camera frame"});
        return output;
    }

    plamatrix::MatrixXd design(static_cast<plamatrix::Index>(valid.size() * 2), 12);
    for (plamatrix::Index row = 0; row < design.rows(); ++row)
    {
        for (plamatrix::Index column = 0; column < design.cols(); ++column)
        {
            design(row, column) = 0.0;
        }
    }
    for (std::size_t index = 0; index < valid.size(); ++index)
    {
        const auto& point = valid[index].ground.position;
        const double x = valid[index].x;
        const double y = valid[index].y;
        const plamatrix::Index firstRow = static_cast<plamatrix::Index>(2 * index);
        const plamatrix::Index secondRow = firstRow + 1;
        design(firstRow, 0) = point[0];
        design(firstRow, 1) = point[1];
        design(firstRow, 2) = point[2];
        design(firstRow, 3) = 1.0;
        design(firstRow, 8) = -x * point[0];
        design(firstRow, 9) = -x * point[1];
        design(firstRow, 10) = -x * point[2];
        design(firstRow, 11) = -x;
        design(secondRow, 4) = point[0];
        design(secondRow, 5) = point[1];
        design(secondRow, 6) = point[2];
        design(secondRow, 7) = 1.0;
        design(secondRow, 8) = -y * point[0];
        design(secondRow, 9) = -y * point[1];
        design(secondRow, 10) = -y * point[2];
        design(secondRow, 11) = -y;
    }

    const auto decomposition = design.jacobiSvd<plamatrix::ComputeFullV>();
    if (decomposition.info() != plamatrix::Success)
    {
        output.status = Status::Failed;
        output.diagnostics.push_back({DiagnosticSeverity::Error,
                                      "resection_svd_failed",
                                      "PlaMatrix failed to solve the deterministic resection design matrix"});
        return output;
    }
    const auto& nullspace = decomposition.matrixV();
    plamatrix::Matrix3d rawRotation;
    std::array<double, 3> rawTranslation{};
    for (int row = 0; row < 3; ++row)
    {
        for (int column = 0; column < 3; ++column)
        {
            rawRotation(row, column) = nullspace(row * 4 + column, 11);
        }
        rawTranslation[static_cast<std::size_t>(row)] = nullspace(row * 4 + 3, 11);
    }
    const double scale = (rawRotation.row(0).norm() + rawRotation.row(1).norm() + rawRotation.row(2).norm()) / 3.0;
    if (!(scale > 1.0e-12) || !std::isfinite(scale))
    {
        output.status = Status::Failed;
        output.diagnostics.push_back({DiagnosticSeverity::Error,
                                      "degenerate_resection_design",
                                      "resection design matrix produced a zero or non-finite camera scale"});
        return output;
    }
    if (determinant(rawRotation) < 0.0)
    {
        for (int row = 0; row < 3; ++row)
        {
            for (int column = 0; column < 3; ++column)
            {
                rawRotation(row, column) = -rawRotation(row, column);
            }
        }
        for (double& value : rawTranslation)
        {
            value = -value;
        }
    }
    for (int row = 0; row < 3; ++row)
    {
        for (int column = 0; column < 3; ++column)
        {
            rawRotation(row, column) /= scale;
        }
    }
    for (double& value : rawTranslation)
    {
        value /= scale;
    }

    const auto rotationSvd = rawRotation.jacobiSvd<plamatrix::ComputeFullU | plamatrix::ComputeFullV>();
    if (rotationSvd.info() != plamatrix::Success)
    {
        output.status = Status::Failed;
        output.diagnostics.push_back({DiagnosticSeverity::Error,
                                      "resection_rotation_failed",
                                      "PlaMatrix failed to project the resection matrix onto SO(3)"});
        return output;
    }
    plamatrix::Matrix3d worldToCamera = rotationSvd.matrixU() * rotationSvd.matrixV().transpose();
    if (determinant(worldToCamera) < 0.0)
    {
        auto u = rotationSvd.matrixU();
        for (int row = 0; row < 3; ++row)
        {
            u(row, 2) *= -1.0;
        }
        worldToCamera = u * rotationSvd.matrixV().transpose();
    }

    placamera::Vector3 center{};
    for (int column = 0; column < 3; ++column)
    {
        center[static_cast<std::size_t>(column)] = 0.0;
        for (int row = 0; row < 3; ++row)
        {
            center[static_cast<std::size_t>(column)] -= worldToCamera(row, column) * rawTranslation[static_cast<std::size_t>(row)];
        }
    }
    placamera::RotationMatrix cameraToWorld{};
    for (int row = 0; row < 3; ++row)
    {
        for (int column = 0; column < 3; ++column)
        {
            cameraToWorld[static_cast<std::size_t>(row * 3 + column)] = worldToCamera(column, row);
        }
    }
    const placamera::Pose pose = placamera::Pose::create(frame->groundFrame(), center, cameraToWorld);
    const placamera::FramePinholeModel candidate = frame->withPose(frame->instanceId(), pose);
    for (const ResectionObservation& observation : observations)
    {
        const auto projection = candidate.groundToImage(observation.point);
        if (!projection || !std::isfinite(projection.value().image.sample) ||
            !std::isfinite(projection.value().image.line) ||
            pointDistance(projection.value().image, observation.pixel) > options.maximumReprojectionErrorPixels)
        {
            continue;
        }
        output.acceptedTrackIds.push_back(observation.trackId);
    }
    if (output.acceptedTrackIds.size() < options.minimumCorrespondences)
    {
        output.status = Status::Failed;
        output.diagnostics.push_back({DiagnosticSeverity::Warning,
                                      "resection_reprojection_rejected",
                                      "the deterministic pose did not satisfy the minimum reprojection support"});
        return output;
    }
    output.status = Status::Success;
    output.pose = pose;
    return output;
}

} // namespace plasfm::registration
