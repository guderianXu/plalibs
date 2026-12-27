#include "plasfm/registration/resection.hpp"
#include "plasfm/geometry/camera_geometry.hpp"
#include "p3p.hpp"
#include "evidence.hpp"
#include "../work.hpp"
#include "../geometry/consensus.hpp"

#include <plamatrix/plamatrix.h>
#include <placamera/frame_camera.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <set>
#include <utility>

namespace plasfm::registration
{
namespace
{

using detail::CalibratedObservation;

std::optional<CalibratedObservation> calibrate(const placamera::FramePinholeModel& frame,
                                              const ResectionObservation& obs)
{
    if (obs.point.frame != frame.groundFrame() ||
        !std::all_of(obs.point.position.begin(), obs.point.position.end(), [](double x) { return std::isfinite(x); }))
        return std::nullopt;
    const auto normalized = frame.pinholeDefinition().undistortPixel(obs.pixel);
    if (!normalized)
        return std::nullopt;
    const auto [x, y] = normalized.value();
    const double norm = std::hypot(x, y, 1.0);
    if (!std::isfinite(norm))
        return std::nullopt;
    return CalibratedObservation{&obs, {x / norm, y / norm, 1.0 / norm}};
}

// Count support by stable track, ground point and measured pixel. Use the
// same definition for the PnP design matrix and for failure diagnostics.
struct IndependentMatches
{
    std::set<EntityId> tracks;
    std::set<placamera::Vector3> positions;
    std::set<std::pair<double, double>> pixels;

    bool insert(const ResectionObservation& obs)
    {
        const auto pixel = std::pair{obs.pixel.sample, obs.pixel.line};
        if (tracks.contains(obs.trackId) || positions.contains(obs.point.position) || pixels.contains(pixel))
            return false;
        tracks.insert(obs.trackId);
        positions.insert(obs.point.position);
        pixels.insert(pixel);
        return true;
    }
};

double determinant(const plamatrix::Matrix3d& matrix) noexcept
{
    return matrix(0, 0) * (matrix(1, 1) * matrix(2, 2) - matrix(1, 2) * matrix(2, 1)) -
           matrix(0, 1) * (matrix(1, 0) * matrix(2, 2) - matrix(1, 2) * matrix(2, 0)) +
           matrix(0, 2) * (matrix(1, 0) * matrix(2, 1) - matrix(1, 1) * matrix(2, 0));
}

std::optional<placamera::Pose> linearPose(const std::vector<CalibratedObservation>& valid)
{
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
        const auto& point = valid[index].measurement->point.position;
        const double x = valid[index].bearing[0] / valid[index].bearing[2];
        const double y = valid[index].bearing[1] / valid[index].bearing[2];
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
        return std::nullopt;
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
        return std::nullopt;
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
        return std::nullopt;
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
    return placamera::Pose::create(valid.front().measurement->point.frame, center, cameraToWorld);
}

struct PoseScore
{
    std::vector<const ResectionObservation*> inliers;
    double squaredError = 0.0;
    std::size_t positiveDepth = 0;

    bool betterThan(const PoseScore& other) const
    {
        return inliers.size() != other.inliers.size() ? inliers.size() > other.inliers.size()
                                                       : squaredError < other.squaredError;
    }
};

PoseScore classify(const placamera::FramePinholeNumericState& camera,
                   const std::vector<CalibratedObservation>& observations,
                   double thresholdSquared)
{
    PoseScore score;
    for (const auto& entry : observations)
    {
        const auto& observation = *entry.measurement;
        const auto projection = camera.groundToImage(observation.point);
        if (!projection || !projection.value().positiveDepth)
            continue;
        ++score.positiveDepth;
        const double dx = projection.value().image.sample - observation.pixel.sample;
        const double dy = projection.value().image.line - observation.pixel.line;
        const double error = dx * dx + dy * dy;
        if (error <= thresholdSquared)
        {
            score.inliers.push_back(&observation);
            score.squaredError += error;
        }
    }
    return score;
}

// Refine the pose only, reclassifying the original observations after each
// accepted step. Keep the last pose if damping cannot improve its support.
void refinePose(placamera::FramePinholeNumericState& camera,
                const std::vector<CalibratedObservation>& observations,
                double thresholdSquared, PoseScore& score, const Callbacks& callbacks)
{
    double damping = 1.0e-3;
    for (int iteration = 0; iteration < 15 && score.squaredError > 1.0e-18; ++iteration)
    {
        if (callbacks.cancelled())
            return;
        plamatrix::Matrix<double, 6, 6> normal = plamatrix::Matrix<double, 6, 6>::Zero();
        plamatrix::Matrix<double, 6, 1> rhs = plamatrix::Matrix<double, 6, 1>::Zero();
        for (const auto* obs : score.inliers)
        {
            const auto projected = camera.groundToImage(obs->point);
            const auto derivative = geometry::projectPointJacobian(camera, obs->point);
            if (!projected || !derivative.succeeded())
                return;
            const auto& point = obs->point.position;
            const auto& center = camera.pose().center;
            const double x = point[0] - center[0], y = point[1] - center[1], z = point[2] - center[2];
            const double residual[2] = {obs->pixel.sample - projected.value().image.sample,
                                        obs->pixel.line - projected.value().image.line};
            for (std::size_t row = 0; row < 2; ++row)
            {
                // applyPoseDelta left-multiplies camera-to-world rotation.
                // For a world point gradient g, J_pose = [g x (X-C), -g].
                const auto& g = (*derivative.value)[row];
                const double j[6] = {g[1] * z - g[2] * y, g[2] * x - g[0] * z,
                                     g[0] * y - g[1] * x, -g[0], -g[1], -g[2]};
                for (int a = 0; a < 6; ++a)
                {
                    rhs(a) += j[a] * residual[row];
                    for (int b = 0; b < 6; ++b)
                        normal(a, b) += j[a] * j[b];
                }
            }
        }
        if (!normal.allFinite() || !rhs.allFinite())
            return;
        // Rotation is in radians while translation follows the arbitrary
        // scene scale. Equilibrate the six Jacobian columns before damping
        // so that a distant scene cannot lose the translation pivots.
        std::array<double, 6> columnNorms{};
        for (int i = 0; i < 6; ++i)
            columnNorms[i] = normal(i, i) > 0.0 ? std::sqrt(normal(i, i)) : 1.0;
        for (int i = 0; i < 6; ++i)
        {
            rhs(i) /= columnNorms[i];
            for (int j = 0; j < 6; ++j)
                normal(i, j) = normal(i, j) / columnNorms[i] / columnNorms[j];
            normal(i, i) += damping;
        }
        auto delta = normal.ldlt().solve(rhs);
        for (int i = 0; i < 6; ++i)
            delta(i) /= columnNorms[i];
        if (!delta.allFinite())
            return;
        auto next = camera;
        next.applyPoseDelta({delta(0), delta(1), delta(2), delta(3), delta(4), delta(5)});
        auto updated = classify(next, observations, thresholdSquared);
        if (updated.betterThan(score))
        {
            camera = std::move(next);
            score = std::move(updated);
            damping = std::max(1.0e-10, damping * 0.25);
        }
        else
        {
            damping *= 10.0;
        }
    }
}

template <typename Evaluate>
void visitTriples(std::size_t n, const Callbacks& callbacks, Evaluate evaluate)
{
    // Exhaust small sets, including every independent fourth-point check.
    // For larger sets use the reference's bounded, reproducible pose search.
    if (n <= 15)
    {
        for (std::size_t i = 0; i + 2 < n; ++i)
            for (std::size_t j = i + 1; j + 1 < n; ++j)
                for (std::size_t k = j + 1; k < n && !callbacks.cancelled(); ++k)
                    evaluate(i, j, k);
        return;
    }
    std::minstd_rand0 generator(1);
    for (int sample = 0; sample < 500; ++sample)
    {
        if (callbacks.cancelled())
            return;
        const auto i = generator() % n;
        auto j = generator() % (n - 1);
        j += j >= i;
        auto k = generator() % (n - 2);
        k += k >= std::min(i, j);
        k += k >= std::max(i, j);
        evaluate(i, j, k);
    }
}

} // namespace

ResectionResult estimateFramePose(const ImageInput& image,
                                  const std::vector<ResectionObservation>& observations,
                                  const ResectionOptions& options)
{
    plasfm::detail::WorkTimer timer(&AttemptWork::resections, observations.size());
    ResectionResult output;
    const auto* frame = dynamic_cast<const placamera::FramePinholeModel*>(image.camera.get());
    if (frame == nullptr || frame->pinholeDefinition().projectionModel() != placamera::FrameProjectionModel::Perspective ||
        frame->pinholeDefinition().depthAxisFlipped())
    {
        output.status = Status::UnsupportedCameraModel;
        output.diagnostics.push_back({DiagnosticSeverity::Error, "unsupported_resection_camera",
                                      "resection requires a perspective, positive-depth FramePinholeModel"});
        return output;
    }
    if (options.minimumCorrespondences < 4 ||
        !(options.maximumReprojectionErrorPixels > 0.0) || !std::isfinite(options.maximumReprojectionErrorPixels))
    {
        output.diagnostics.push_back({DiagnosticSeverity::Error, "insufficient_resection_correspondences",
                                      "resection requires at least four observations and a finite positive threshold"});
        return output;
    }

    std::vector<CalibratedObservation> valid;
    valid.reserve(observations.size());
    IndependentMatches independent;
    for (const auto& obs : observations)
    {
        const auto calibrated = calibrate(*frame, obs);
        if (calibrated && independent.insert(obs))
            valid.push_back(*calibrated);
    }
    output.independentCorrespondences = valid.size();
    if (observations.size() < options.minimumCorrespondences)
    {
        output.diagnostics.push_back({DiagnosticSeverity::Error, "insufficient_resection_correspondences",
                                      "fewer observations than the requested resection minimum"});
        return output;
    }
    if (valid.size() < options.minimumCorrespondences)
    {
        output.diagnostics.push_back({DiagnosticSeverity::Error, "invalid_resection_correspondences",
                                      "not enough independent correspondences in the camera frame"});
        return output;
    }

    const double thresholdSquared = options.maximumReprojectionErrorPixels * options.maximumReprojectionErrorPixels;
    auto camera = placamera::FramePinholeNumericState::fromModel(*frame);
    PoseScore best;
    const auto consider = [&](const placamera::Pose& pose) {
        camera.setPose(pose);
        auto score = classify(camera, valid, thresholdSquared);
        output.poseTested = true;
        output.positiveDepth = std::max(output.positiveDepth, score.positiveDepth);
        if (score.betterThan(best))
        {
            output.pose = pose;
            best = std::move(score);
        }
    };
    const auto cancelled = [&] {
        if (!options.callbacks.cancelled())
            return false;
        output.status = Status::Cancelled;
        output.pose.reset();
        return true;
    };
    if (cancelled())
        return output;
    if (valid.size() >= 6)
    {
        if (const auto linear = linearPose(valid))
            consider(*linear);
    }
    if (best.inliers.size() < valid.size())
    {
        visitTriples(valid.size(), options.callbacks, [&](std::size_t i, std::size_t j, std::size_t k) {
            for (const auto& pose : detail::solveP3P({valid[i], valid[j], valid[k]}))
                consider(pose);
        });
    }
    if (cancelled())
        return output;
    if (output.pose && best.inliers.size() >= 4)
    {
        camera.setPose(*output.pose);
        refinePose(camera, valid, thresholdSquared, best, options.callbacks);
        if (cancelled())
            return output;
        output.positiveDepth = best.positiveDepth;
        output.geometricInliers = best.inliers.size();
        if (best.inliers.size() >= options.minimumCorrespondences)
        {
            output.status = Status::Success;
            output.pose = camera.pose();
            for (const auto* obs : best.inliers)
                output.acceptedTrackIds.push_back(obs->trackId);
            return output;
        }
    }
    output.geometricInliers = best.inliers.size();
    if (output.pose) output.positiveDepth = best.positiveDepth;
    output.pose.reset();
    output.diagnostics.push_back({DiagnosticSeverity::Warning, "resection_reprojection_rejected",
                                  "no pose satisfied the minimum reprojection support"});
    return output;
}

ResectionResult detail::resectTracks(const ImageInput& image, const std::vector<ResectionObservation>& observations,
                                     std::uint64_t seed, const Callbacks& callbacks)
{
    plasfm::detail::WorkTimer timer(&AttemptWork::resections, observations.size());
    // Different raw track hypotheses can share a pixel. Retain them until
    // the pose disambiguates them. P3P itself rejects coincident rays.
    const auto& frame = dynamic_cast<const placamera::FramePinholeModel&>(*image.camera);
    std::vector<CalibratedObservation> valid;
    for (const auto& obs : observations)
        if (const auto entry = calibrate(frame, obs))
            valid.push_back(*entry);
    ResectionResult result;
    if (valid.size() < 5)
        return result;

    using geometry::detail::ConsensusLevels;
    auto camera = placamera::FramePinholeNumericState::fromModel(frame);
    const auto size = frame.imageSize();
    const double gate = 0.002 * (static_cast<double>(size.samples) + size.lines);
    const ConsensusLevels levels(gate);
    ConsensusLevels::Counts best{};
    std::array<std::optional<placamera::Pose>, ConsensusLevels::count> models;
    geometry::detail::SampleSequence samples(seed);
    std::set<std::array<std::size_t, 3>> tested;
    for (int sample = 0; sample < 500; ++sample)
    {
        if (callbacks.cancelled())
            return {};
        const auto indices = samples.draw<3>(valid.size());
        if (!tested.insert(indices).second)
            continue;
        const auto [a, b, c] = indices;
        for (const auto& pose : solveP3P({valid[a], valid[b], valid[c]}))
        {
            camera.setPose(pose);
            ConsensusLevels::Counts counts{};
            for (const auto& entry : valid)
            {
                const auto& obs = *entry.measurement;
                const auto projection = camera.groundToImage(obs.point);
                if (!projection)
                    continue;
                const double dx = projection.value().image.sample - obs.pixel.sample;
                const double dy = projection.value().image.line - obs.pixel.line;
                levels.add(counts, dx * dx + dy * dy);
            }
            for (std::size_t i = 0; i < counts.size(); ++i)
            {
                if (counts[i] > best[i])
                {
                    best[i] = counts[i];
                    models[i] = pose;
                }
            }
        }
    }

    const auto level = levels.select(best);
    if (!models[level])
        return {};
    result.poseTested = true;
    camera.setPose(*models[level]);
    // Start with the selected level as a squared pixel budget, then
    // reclassify against the full sensor tolerance after each fixed-set fit.
    // Membership may shrink as well as grow, particularly near a planar scene.
    auto score = classify(camera, valid, levels.tolerance[level]);
    for (int step = 0; step < 5; ++step)
    {
        if (score.inliers.size() < 3)
        {
            result.geometricInliers = score.inliers.size();
            result.positiveDepth = score.positiveDepth;
            return result;
        }
        // classify() preserves input order, so the mask is an ordered subset.
        std::vector<CalibratedObservation> fixed;
        fixed.reserve(score.inliers.size());
        auto next = score.inliers.begin();
        for (const auto& entry : valid)
            if (next != score.inliers.end() && entry.measurement == *next)
            {
                fixed.push_back(entry);
                ++next;
            }
        refinePose(camera, fixed, std::numeric_limits<double>::max(), score, callbacks);
        if (callbacks.cancelled())
            return {};
        auto fresh = classify(camera, valid, gate * gate);
        const bool unchanged = fresh.inliers == score.inliers;
        score = std::move(fresh);
        if (unchanged)
            break;
    }

    // Repeated image/ground coordinates cannot establish a new pose by
    // themselves. Require a fourth independent correspondence beyond P3P.
    std::set<placamera::Vector3> positions;
    std::set<std::pair<double, double>> pixels;
    for (const auto* obs : score.inliers)
    {
        positions.insert(obs->point.position);
        pixels.emplace(obs->pixel.sample, obs->pixel.line);
        result.acceptedTrackIds.push_back(obs->trackId);
    }
    result.geometricInliers = std::min(positions.size(), pixels.size());
    result.positiveDepth = score.positiveDepth;
    if (score.inliers.size() < 5 || positions.size() < 4 || pixels.size() < 4)
    {
        result.acceptedTrackIds.clear();
        return result;
    }
    result.status = Status::Success;
    result.pose = camera.pose();
    return result;
}

RegistrationFailure detail::evidence(const ImageInput& image, const std::vector<ResectionObservation>& matches,
                                     std::size_t minimum, const ResectionResult* estimate)
{
    RegistrationFailure report;
    report.imageId = image.id;
    report.minimumCorrespondences = minimum;
    report.rawCorrespondences = matches.size();
    const auto* frame = dynamic_cast<const placamera::FramePinholeModel*>(image.camera.get());
    IndependentMatches independent;
    if (frame)
        for (const auto& obs : matches)
            if (calibrate(*frame, obs))
                independent.insert(obs);
    report.independentCorrespondences = independent.tracks.size();
    report.resectionAttempted = estimate && (estimate->poseTested || report.independentCorrespondences >= minimum);
    if (estimate)
    {
        report.geometricInliers = std::min(estimate->geometricInliers, report.independentCorrespondences);
        report.positiveDepth = estimate->positiveDepth;
    }
    if (report.independentCorrespondences < minimum)
    {
        report.stage = RegistrationStage::Correspondences;
        report.reason = "insufficient_2d_3d";
    }
    else
    {
        report.stage = RegistrationStage::Resection;
        report.reason = !estimate || !estimate->poseTested ? "resection_no_pose" :
            estimate->positiveDepth < minimum ? "insufficient_positive_depth" : "insufficient_geometric_inliers";
    }
    return report;
}

} // namespace plasfm::registration
