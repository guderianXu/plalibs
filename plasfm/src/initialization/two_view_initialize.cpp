#include "plasfm/initialization/two_view_initialize.hpp"

#include "plasfm/geometry/camera_geometry.hpp"
#include "five_point_essential.hpp"
#include "track_pair.hpp"

#include <placamera/frame_camera.h>
#include <placamera/frame_numeric_state.h>
#include <plamatrix/dense/matrix.h>
#include <plamatrix/dense/svd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <unordered_map>
#include <utility>

namespace plasfm::initialization
{

namespace
{

using Matrix3 = plamatrix::Matrix3d;
using Vector3 = plamatrix::Vector3d;

struct Correspondence
{
    EntityId matchId = 0;
    Observation first;
    Observation second;
    placamera::Vector3 firstBearing{};
    placamera::Vector3 secondBearing{};
};

TwoViewResult failure(TwoViewStatus status,
                      const InitialPairCandidate& pair,
                      std::string message)
{
    TwoViewResult result;
    result.status = status;
    result.pairId = pair.pairId;
    result.firstImageId = pair.firstImageId;
    result.secondImageId = pair.secondImageId;
    result.message = std::move(message);
    return result;
}

double dot(const placamera::Vector3& first, const placamera::Vector3& second)
{
    return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

placamera::Vector3 normalize(placamera::Vector3 value)
{
    const double length = std::sqrt(dot(value, value));
    if (!std::isfinite(length) || length <= 1.0e-12)
    {
        return {{std::numeric_limits<double>::quiet_NaN(),
                 std::numeric_limits<double>::quiet_NaN(),
                 std::numeric_limits<double>::quiet_NaN()}};
    }
    for (double& component : value)
    {
        component /= length;
    }
    return value;
}

placamera::Vector3 transposeMultiply(const placamera::RotationMatrix& rotation,
                                     const placamera::Vector3& value)
{
    return {{rotation[0] * value[0] + rotation[3] * value[1] + rotation[6] * value[2],
             rotation[1] * value[0] + rotation[4] * value[1] + rotation[7] * value[2],
             rotation[2] * value[0] + rotation[5] * value[1] + rotation[8] * value[2]}};
}

bool finite(const placamera::Vector3& value)
{
    return std::all_of(value.begin(), value.end(), [](double component) { return std::isfinite(component); });
}

std::optional<placamera::Vector3> localBearing(const placamera::FramePinholeModel& camera,
                                               const placamera::ImageCoordinate& pixel)
{
    const auto locus = camera.imageToImagingLocus(pixel);
    if (!locus)
    {
        return std::nullopt;
    }
    const placamera::Vector3 local = normalize(transposeMultiply(camera.pose().cameraToWorldRotation,
                                                                 locus.value().direction));
    if (!finite(local))
    {
        return std::nullopt;
    }
    return local;
}

double determinant(const Matrix3& matrix)
{
    return matrix(0, 0) * (matrix(1, 1) * matrix(2, 2) - matrix(1, 2) * matrix(2, 1)) -
           matrix(0, 1) * (matrix(1, 0) * matrix(2, 2) - matrix(1, 2) * matrix(2, 0)) +
           matrix(0, 2) * (matrix(1, 0) * matrix(2, 1) - matrix(1, 1) * matrix(2, 0));
}

Matrix3 toEssential(const plamatrix::MatrixXd& design)
{
    const auto decomposition = design.jacobiSvd<plamatrix::ComputeFullV>();
    if (decomposition.info() != plamatrix::Success)
    {
        return Matrix3::Zero();
    }
    Matrix3 essential;
    const auto& v = decomposition.matrixV();
    for (int row = 0; row < 3; ++row)
    {
        for (int column = 0; column < 3; ++column)
        {
            essential(row, column) = v(row * 3 + column, 8);
        }
    }
    const auto essentialSvd = essential.jacobiSvd<plamatrix::ComputeFullU | plamatrix::ComputeFullV>();
    if (essentialSvd.info() != plamatrix::Success)
    {
        return Matrix3::Zero();
    }
    const auto& singular = essentialSvd.singularValues();
    const double scale = 0.5 * (singular(0) + singular(1));
    Matrix3 diagonal = Matrix3::Zero();
    diagonal(0, 0) = scale;
    diagonal(1, 1) = scale;
    return essentialSvd.matrixU() * diagonal * essentialSvd.matrixV().transpose();
}

struct PoseCandidate
{
    Matrix3 rotation;
    placamera::Vector3 translation{};
};

std::vector<PoseCandidate> decompose(const Matrix3& essential)
{
    const auto decomposition = essential.jacobiSvd<plamatrix::ComputeFullU | plamatrix::ComputeFullV>();
    if (decomposition.info() != plamatrix::Success)
    {
        return {};
    }
    Matrix3 u = decomposition.matrixU();
    Matrix3 v = decomposition.matrixV();
    if (determinant(u) < 0.0)
    {
        for (int row = 0; row < 3; ++row)
        {
            u(row, 2) *= -1.0;
        }
    }
    if (determinant(v) < 0.0)
    {
        // Flip the right singular vector associated with the zero singular value.
        for (int row = 0; row < 3; ++row)
        {
            v(row, 2) *= -1.0;
        }
    }
    Matrix3 w = Matrix3::Zero();
    w(0, 1) = -1.0;
    w(1, 0) = 1.0;
    w(2, 2) = 1.0;
    const Matrix3 vt = v.transpose();
    const Matrix3 r1 = u * w * vt;
    const Matrix3 r2 = u * w.transpose() * vt;
    const placamera::Vector3 translation{{u(0, 2), u(1, 2), u(2, 2)}};
    std::vector<PoseCandidate> candidates;
    for (const Matrix3& rotation : {r1, r2})
    {
        Matrix3 corrected = rotation;
        if (determinant(corrected) < 0.0)
        {
            corrected *= -1.0;
        }
        candidates.push_back({corrected, translation});
        candidates.push_back({corrected, {{-translation[0], -translation[1], -translation[2]}}});
    }
    return candidates;
}

placamera::Pose relativePose(const placamera::FrameId& frame, const PoseCandidate& candidate)
{
    const placamera::RotationMatrix cameraToWorld{{candidate.rotation(0, 0), candidate.rotation(1, 0),
                                                    candidate.rotation(2, 0), candidate.rotation(0, 1),
                                                    candidate.rotation(1, 1), candidate.rotation(2, 1),
                                                    candidate.rotation(0, 2), candidate.rotation(1, 2),
                                                    candidate.rotation(2, 2)}};
    const placamera::Vector3 center{{-(cameraToWorld[0] * candidate.translation[0] +
                                      cameraToWorld[1] * candidate.translation[1] +
                                      cameraToWorld[2] * candidate.translation[2]),
                                     -(cameraToWorld[3] * candidate.translation[0] +
                                      cameraToWorld[4] * candidate.translation[1] +
                                      cameraToWorld[5] * candidate.translation[2]),
                                     -(cameraToWorld[6] * candidate.translation[0] +
                                      cameraToWorld[7] * candidate.translation[1] +
                                      cameraToWorld[8] * candidate.translation[2])}};
    return placamera::Pose::create(frame, center, cameraToWorld);
}

} // namespace

std::vector<placamera::Pose> detail::relativePoses(const plamatrix::Matrix3d& essential,
                                                  const placamera::FrameId& frame)
{
    std::vector<placamera::Pose> poses;
    for (const auto& candidate : decompose(essential))
        poses.push_back(relativePose(frame, candidate));
    return poses;
}

TwoViewResult initializeTwoView(const Problem& problem, const InitialPairCandidate& pair,
                                const PairTrialOptions& trial)
{
    const ImageInput* firstImage = nullptr;
    const ImageInput* secondImage = nullptr;
    for (const ImageInput& image : problem.images)
    {
        if (image.id == pair.firstImageId)
        {
            firstImage = &image;
        }
        if (image.id == pair.secondImageId)
        {
            secondImage = &image;
        }
    }
    if (firstImage == nullptr || secondImage == nullptr || !firstImage->camera || !secondImage->camera)
    {
        return failure(TwoViewStatus::InvalidInput, pair, "initial pair references missing cameras");
    }

    const auto* firstFrame = dynamic_cast<const placamera::FramePinholeModel*>(firstImage->camera.get());
    const auto* secondFrame = dynamic_cast<const placamera::FramePinholeModel*>(secondImage->camera.get());
    if (firstFrame == nullptr || secondFrame == nullptr)
    {
        return failure(TwoViewStatus::UnsupportedCameraModel, pair,
                       "two-view initialization currently requires frame pinhole cameras");
    }
    if (firstFrame->groundFrame() != secondFrame->groundFrame())
    {
        return failure(TwoViewStatus::InvalidInput, pair, "initial pair cameras use different coordinate frames");
    }

    std::unordered_map<EntityId, const Observation*> observations;
    observations.reserve(problem.observations.size());
    for (const Observation& observation : problem.observations)
    {
        observations.emplace(observation.id, &observation);
    }
    const VerifiedPair* verifiedPair = nullptr;
    for (const VerifiedPair& candidate : problem.verifiedPairs)
    {
        if (candidate.id == pair.pairId)
        {
            verifiedPair = &candidate;
            break;
        }
    }
    if (verifiedPair == nullptr)
    {
        return failure(TwoViewStatus::InvalidInput, pair, "initial pair ID was not found in the problem");
    }

    std::vector<Correspondence> correspondences;
    correspondences.reserve(verifiedPair->inliers.size());
    for (const VerifiedMatch& match : verifiedPair->inliers)
    {
        const auto first = observations.find(match.firstObservationId);
        const auto second = observations.find(match.secondObservationId);
        if (first == observations.end() || second == observations.end() ||
            first->second->imageId != pair.firstImageId || second->second->imageId != pair.secondImageId)
        {
            continue;
        }
        const auto firstBearing = localBearing(*firstFrame, first->second->pixel);
        const auto secondBearing = localBearing(*secondFrame, second->second->pixel);
        if (!firstBearing || !secondBearing)
        {
            continue;
        }
        correspondences.push_back({match.id, *first->second, *second->second, *firstBearing, *secondBearing});
    }
    if (correspondences.size() < 5)
    {
        return failure(TwoViewStatus::InsufficientCorrespondences, pair,
                       "two-view initialization requires at least five valid correspondences");
    }

    // Five-point windows must not depend on the order in which the
    // upstream matcher happened to deliver the same verified matches.
    std::sort(correspondences.begin(), correspondences.end(),
              [](const Correspondence& a, const Correspondence& b) {
                  return a.first.id != b.first.id ? a.first.id < b.first.id : a.second.id < b.second.id;
              });

    const auto buildEightPointDesign = [&]() {
        plamatrix::MatrixXd design(static_cast<plamatrix::Index>(correspondences.size()), 9);
        for (plamatrix::Index row = 0; row < design.rows(); ++row)
        {
            const auto& first = correspondences[static_cast<std::size_t>(row)].firstBearing;
            const auto& second = correspondences[static_cast<std::size_t>(row)].secondBearing;
            const double values[9]{second[0] * first[0], second[0] * first[1], second[0] * first[2],
                                   second[1] * first[0], second[1] * first[1], second[1] * first[2],
                                   second[2] * first[0], second[2] * first[1], second[2] * first[2]};
            for (int column = 0; column < 9; ++column)
            {
                design(row, column) = values[column];
            }
        }
        return design;
    };

    // The matching stage owns RANSAC.  We therefore enumerate a bounded,
    // deterministic set of five-match windows only to cover a degenerate
    // ordering in an otherwise verified inlier list; no random sampling or
    // outlier decision is made here.
    std::vector<Matrix3> essentialCandidates;
    const std::size_t subsetCount = correspondences.size() - 4;
    const std::size_t stride = std::max<std::size_t>(1, subsetCount / 8);
    std::size_t windows = 0;
    for (std::size_t begin = 0; begin < subsetCount && windows < 16; begin += stride, ++windows)
    {
        if (trial.callbacks.cancelled())
            return failure(TwoViewStatus::Degenerate, pair, "cancelled");
        std::array<placamera::Vector3, 5> first{};
        std::array<placamera::Vector3, 5> second{};
        for (std::size_t offset = 0; offset < 5; ++offset)
        {
            first[offset] = correspondences[begin + offset].firstBearing;
            second[offset] = correspondences[begin + offset].secondBearing;
        }
        const auto candidates = fivePointEssentialCandidates(first, second);
        essentialCandidates.insert(essentialCandidates.end(), candidates.begin(), candidates.end());
    }
    if (subsetCount > 1 && (subsetCount - 1) % stride != 0)
    {
        if (trial.callbacks.cancelled())
            return failure(TwoViewStatus::Degenerate, pair, "cancelled");
        std::array<placamera::Vector3, 5> first{};
        std::array<placamera::Vector3, 5> second{};
        const std::size_t begin = subsetCount - 1;
        for (std::size_t offset = 0; offset < 5; ++offset)
        {
            first[offset] = correspondences[begin + offset].firstBearing;
            second[offset] = correspondences[begin + offset].secondBearing;
        }
        const auto candidates = fivePointEssentialCandidates(first, second);
        essentialCandidates.insert(essentialCandidates.end(), candidates.begin(), candidates.end());
    }

    Matrix3 essential = Matrix3::Zero();
    if (essentialCandidates.empty() && correspondences.size() >= 8)
    {
        essential = toEssential(buildEightPointDesign());
    }
    else if (!essentialCandidates.empty())
    {
        essential = essentialCandidates.front();
    }
    if (essential.norm() <= 1.0e-12 || !essential.allFinite())
    {
        return failure(TwoViewStatus::Degenerate, pair, "essential matrix estimation was degenerate");
    }

    const placamera::RotationMatrix identity{{1.0, 0.0, 0.0,
                                               0.0, 1.0, 0.0,
                                               0.0, 0.0, 1.0}};
    const placamera::Pose firstPose = placamera::Pose::create(firstFrame->groundFrame(), {0.0, 0.0, 0.0}, identity);
    const placamera::FramePinholeModel firstRelative = firstFrame->withPose(firstFrame->instanceId(), firstPose);

    TwoViewResult result;
    result.status = TwoViewStatus::Degenerate;
    result.pairId = pair.pairId;
    result.firstImageId = pair.firstImageId;
    result.secondImageId = pair.secondImageId;
    std::size_t bestCount = 0;
    double bestSupport = 0;
    const bool robust = trial.robustThresholdPixels > 0;
    // Prefer a model consistent at subpixel roundoff when cheirality cannot
    // distinguish it from a model with a non-negligible reprojection error.
    constexpr double exactFitTolerancePixels = 1.0e-6;
    bool bestWasExact = false;
    const auto evaluateEssential = [&](const Matrix3& candidateEssential) {
        for (const auto& secondPose : detail::relativePoses(candidateEssential, firstFrame->groundFrame()))
        {
            const placamera::FramePinholeModel secondRelative = secondFrame->withPose(secondFrame->instanceId(), secondPose);
            result.evaluatedPose = true;
            std::size_t count = 0, positiveDepth = 0;
            bool exact = true;
            double support = 0;
            std::vector<EntityId> accepted;
            for (const Correspondence& correspondence : correspondences)
            {
                const auto triangulation = geometry::triangulatePair(firstRelative,
                                                                      correspondence.first.pixel,
                                                                      secondRelative,
                                                                      correspondence.second.pixel);
                if (triangulation.succeeded())
                {
                    ++positiveDepth;
                    if (robust)
                    {
                        const double r = triangulation.value->rmsReprojectionPixels / trial.robustThresholdPixels;
                        if (!(r < 1))
                            continue;
                        support += 1 - r * r;
                    }
                    ++count;
                    exact = exact && triangulation.value->rmsReprojectionPixels <= exactFitTolerancePixels;
                    accepted.push_back(correspondence.matchId);
                }
            }
            result.positiveDepth = std::max(result.positiveDepth, positiveDepth);
            const bool better = count > bestCount || (count == bestCount && count > 0 && exact && !bestWasExact);
            if (robust ? count >= 5 && (support > bestSupport || (support == bestSupport && better)) : better)
            {
                bestSupport = support;
                bestCount = count;
                bestWasExact = exact;
                result.status = count >= 5 ? TwoViewStatus::Success : TwoViewStatus::Degenerate;
                result.firstPose = firstPose;
                result.secondPose = secondPose;
                result.cheiralityInliers = count;
                result.acceptedMatchIds = std::move(accepted);
            }
        }
    };
    if (!essentialCandidates.empty())
    {
        for (const Matrix3& candidate : essentialCandidates)
        {
            if (trial.callbacks.cancelled())
                return failure(TwoViewStatus::Degenerate, pair, "cancelled");
            evaluateEssential(candidate);
        }
    }
    else
    {
        evaluateEssential(essential);
    }
    if (!result.succeeded())
    {
        result.message = "none of the relative-pose branches produced five positive-depth points";
    }
    return result;
}

} // namespace plasfm::initialization
