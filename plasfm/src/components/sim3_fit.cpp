#include "plasfm/components/sim3_fit.hpp"

#include <plamatrix/dense/matrix.h>
#include <plamatrix/dense/svd.h>

#include <cmath>
#include <limits>

namespace plasfm::components
{

namespace
{

double determinant(const plamatrix::Matrix3d& matrix) noexcept
{
    return matrix(0, 0) * (matrix(1, 1) * matrix(2, 2) - matrix(1, 2) * matrix(2, 1)) -
           matrix(0, 1) * (matrix(1, 0) * matrix(2, 2) - matrix(1, 2) * matrix(2, 0)) +
           matrix(0, 2) * (matrix(1, 0) * matrix(2, 1) - matrix(1, 1) * matrix(2, 0));
}

bool finite(const std::array<double, 3>& value) noexcept
{
    for (const double component : value)
    {
        if (!std::isfinite(component))
        {
            return false;
        }
    }
    return true;
}

} // namespace

std::array<double, 3> SimilarityTransform::apply(const std::array<double, 3>& point) const noexcept
{
    return {{scale * (rotation[0] * point[0] + rotation[1] * point[1] + rotation[2] * point[2]) +
                 translation[0],
             scale * (rotation[3] * point[0] + rotation[4] * point[1] + rotation[5] * point[2]) +
                 translation[1],
             scale * (rotation[6] * point[0] + rotation[7] * point[1] + rotation[8] * point[2]) +
                 translation[2]}};
}

placamera::Pose SimilarityTransform::applyPose(const placamera::Pose& pose,
                                               const placamera::FrameId& targetFrame) const
{
    placamera::RotationMatrix orientation{};
    for (std::size_t row = 0; row < 3; ++row)
        for (std::size_t column = 0; column < 3; ++column)
            for (std::size_t k = 0; k < 3; ++k)
                orientation[3 * row + column] += rotation[3 * row + k] * pose.cameraToWorldRotation[3 * k + column];
    return placamera::Pose::create(targetFrame, apply(pose.center), orientation);
}

SimilarityFitResult fitSimilarity(const std::vector<SimilarityCorrespondence>& correspondences,
                                   std::size_t minimumCorrespondences)
{
    SimilarityFitResult output;
    if (minimumCorrespondences < 3 || correspondences.size() < minimumCorrespondences)
    {
        output.message = "similarity fitting requires at least three correspondences";
        return output;
    }
    double weightSum = 0;
    for (const SimilarityCorrespondence& correspondence : correspondences)
    {
        weightSum += correspondence.weight;
        if (!(correspondence.weight > 0) || !std::isfinite(weightSum) ||
            !finite(correspondence.source) || !finite(correspondence.target))
        {
            output.message = "similarity correspondences must be finite with positive weights";
            return output;
        }
    }

    std::array<double, 3> sourceMean{};
    std::array<double, 3> targetMean{};
    for (const SimilarityCorrespondence& correspondence : correspondences)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            sourceMean[axis] += correspondence.weight * correspondence.source[axis] / weightSum;
            targetMean[axis] += correspondence.weight * correspondence.target[axis] / weightSum;
        }
    }

    plamatrix::Matrix3d covariance = plamatrix::Matrix3d::Zero();
    double sourceVariance = 0.0;
    for (const SimilarityCorrespondence& correspondence : correspondences)
    {
        std::array<double, 3> sourceDelta{};
        std::array<double, 3> targetDelta{};
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            sourceDelta[axis] = correspondence.source[axis] - sourceMean[axis];
            targetDelta[axis] = correspondence.target[axis] - targetMean[axis];
            sourceVariance += correspondence.weight * sourceDelta[axis] * sourceDelta[axis] / weightSum;
        }
        for (int row = 0; row < 3; ++row)
        {
            for (int column = 0; column < 3; ++column)
            {
                covariance(row, column) += targetDelta[static_cast<std::size_t>(row)] *
                                           sourceDelta[static_cast<std::size_t>(column)] * correspondence.weight / weightSum;
            }
        }
    }
    if (!(sourceVariance > 0.0) || !std::isfinite(sourceVariance) || !covariance.allFinite())
    {
        output.message = "similarity source points are degenerate";
        return output;
    }

    // A planar camera path has rank two. Its tiny third column can prevent
    // the fixed-size Jacobi sweep's relative convergence test from settling.
    // Use PlaMatrix's general SVD with orthonormal completion in that case.
    constexpr auto factors = plamatrix::ComputeFullU | plamatrix::ComputeFullV;
    const auto decomposition = covariance.jacobiSvd<factors>();
    plamatrix::Matrix3d u, v;
    plamatrix::Vector3d singular;
    const auto extract = [&](const auto& svd) {
        u = svd.matrixU();
        v = svd.matrixV();
        singular = svd.singularValues();
    };
    if (decomposition.info() == plamatrix::Success)
        extract(decomposition);
    else
    {
        const plamatrix::MatrixXd dynamic = covariance;
        const auto fallback = dynamic.jacobiSvd<factors>();
        if (fallback.info() != plamatrix::Success)
        {
            output.message = "PlaMatrix failed to factor the similarity covariance";
            return output;
        }
        extract(fallback);
    }
    // Rank two determines a proper rotation. Rank one leaves the roll
    // about a collinear camera trajectory or point set entirely arbitrary.
    if (!(singular(1) > 3.0 * std::numeric_limits<double>::epsilon() * singular(0)))
    {
        output.message = "collinear similarity correspondences do not determine a rotation";
        return output;
    }
    output.shapeRatio = singular(1) / singular(0);
    const double orientation = determinant(u * v.transpose()) < 0.0 ? -1.0 : 1.0;
    plamatrix::Matrix3d correction = plamatrix::Matrix3d::Identity();
    correction(2, 2) = orientation;
    const plamatrix::Matrix3d rotation = u * correction * v.transpose();
    const double scaleNumerator = singular(0) + singular(1) + orientation * singular(2);
    const double scale = scaleNumerator / sourceVariance;
    if (!(scale > 0.0) || !std::isfinite(scale) || !rotation.allFinite())
    {
        output.message = "similarity fit has no finite positive scale";
        return output;
    }

    output.transform.scale = scale;
    for (int row = 0; row < 3; ++row)
    {
        for (int column = 0; column < 3; ++column)
        {
            output.transform.rotation[static_cast<std::size_t>(row * 3 + column)] = rotation(row, column);
        }
    }
    for (std::size_t row = 0; row < 3; ++row)
    {
        double transformedMean = 0.0;
        for (std::size_t column = 0; column < 3; ++column)
        {
            transformedMean += output.transform.rotation[row * 3 + column] * sourceMean[column];
        }
        output.transform.translation[row] = targetMean[row] - scale * transformedMean;
    }

    double squaredError = 0.0;
    for (const SimilarityCorrespondence& correspondence : correspondences)
    {
        const auto transformed = output.transform.apply(correspondence.source);
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            const double residual = transformed[axis] - correspondence.target[axis];
            squaredError += correspondence.weight * residual * residual;
        }
    }
    output.rms = std::sqrt(squaredError / weightSum);
    output.succeeded = std::isfinite(output.rms);
    if (!output.succeeded)
    {
        output.message = "similarity fit produced a non-finite residual";
    }
    return output;
}

} // namespace plasfm::components
