#include "calibration.hpp"
#include "bundle/policy.hpp"

#include <placamera/frame_camera.h>
#include <plamatrix/dense/matrix.h>
#include <plamatrix/dense/svd.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <numeric>
#include <unordered_map>

namespace plasfm::detail
{
namespace
{
using Frame = placamera::FramePinholeModel;
using Vec = placamera::Vector3;
using Key = std::pair<EntityId, EntityId>;

struct Scatter
{
    std::size_t count = 0;
    Vec center{};
    plamatrix::Matrix3d covariance = plamatrix::Matrix3d::Zero();

    void add(const Vec& p)
    {
        ++count;
        Vec delta{};
        for (int i = 0; i < 3; ++i)
        {
            delta[i] = p[i] - center[i];
            center[i] += delta[i] / count;
        }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                covariance(i,j) += delta[i] * (p[j] - center[j]);
    }

    double ratio() const
    {
        if (count < 4 || !covariance.allFinite())
            return 0;
        const auto svd = covariance.jacobiSvd<plamatrix::ComputeFullV>();
        if (svd.info() != plamatrix::Success)
            return 0;
        const auto& s = svd.singularValues();
        return s(0) > 0 ? std::sqrt(std::max(0.0, s(2) / s(0))) : 0;
    }
};

struct Group
{
    CalibrationReport report;
    std::vector<double> parallax;
    Vec axis{};
};

void weak(CalibrationReport& r, const char* reason)
{
    r.confidence = FocalConfidence::Low;
    r.reasons.emplace_back(reason);
}

void checkDistortion(CalibrationReport& r)
{
    const plabundle::CalibrationOptions limits;
    using P = plabundle::IntrinsicParameter;
    const auto check = [&](P parameter, double value, double bound) {
        const auto i = static_cast<std::size_t>(parameter);
        if (!r.effectiveIntrinsicMask[i])
            return false;
        r.distortionReleased = true;
        r.atLimitMask[i] = std::abs(value) >= bound * (1.0 - 1e-6);
        return r.atLimitMask[i];
    };
    const auto& k = r.finalCalibration;
    const bool k1 = check(P::RadialK1, k.k1, limits.maxSharedRadialK1Abs);
    const bool k2 = check(P::RadialK2, k.k2, limits.maxSharedRadialK2Abs);
    const bool k3 = check(P::RadialK3, k.k3, limits.maxSharedRadialK3Abs);
    const bool k4 = check(P::RadialK4, k.k4, limits.maxSharedRadialK4Abs);
    const bool p1 = check(P::TangentialP1, k.p1, limits.maxSharedTangentialP1Abs);
    const bool p2 = check(P::TangentialP2, k.p2, limits.maxSharedTangentialP2Abs);
    const bool p3 = check(P::TangentialP3, k.p3, limits.maxSharedTangentialP3Abs);
    const bool p4 = check(P::TangentialP4, k.p4, limits.maxSharedTangentialP4Abs);
    if (k1 || k2 || k3 || k4) weak(r, "large_radial_distortion");
    if (p1 || p2 || p3 || p4) weak(r, "tangential_limit");
}

void photoEvidence(CalibrationReport& r, FocalSource source, std::size_t consensus)
{
    r.source = source;
    if (source == FocalSource::DiagonalPrior)
    {
        weak(r, "diagonal_prior");
        r.observability = FocalObservability::Weak;
    }
    else if (source == FocalSource::Geometry && r.observability != FocalObservability::Weak)
    {
        if (consensus < 2)
        {
            weak(r, "single_focal_pair");
            r.observability = FocalObservability::Weak;
        }
        else
        {
            r.observability = FocalObservability::Supported;
            if (r.confidence == FocalConfidence::Conditional)
                r.confidence = FocalConfidence::Supported;
        }
    }
}
} // namespace

void assessCalibration(const Problem& input, Result& result, const Options& options, bool aggregate)
{
    std::unordered_map<EntityId, const ImageInput*> originals;
    std::unordered_map<EntityId, const CameraQuality*> support;
    for (const auto& image : input.images)
        originals.emplace(image.id, &image);
    for (const auto& c : result.quality.cameras)
        support.emplace(c.imageId, &c);
    std::map<EntityId, Scatter> structure;
    for (const auto& point : result.points)
        structure[point.componentId].add(point.position.position);
    std::map<Key, Group> groups;
    for (auto& c : result.cameras)
    {
        if (!c.registered || !c.pose)
            continue;
        const auto& image = *originals.at(c.imageId);
        const auto* before = dynamic_cast<const Frame*>(image.camera.get());
        const auto* after = dynamic_cast<const Frame*>(c.model.get());
        if (!before || !after)
            continue;
        const double start = before->pinholeDefinition().intrinsics().focalX;
        const double final = after->pinholeDefinition().intrinsics().focalX;
        const double drift = final / start - 1;
        if (!aggregate)
        {
            c.effectiveIntrinsicMask = result.effectiveIntrinsicMask;
            if (options.intrinsicPolicy == IntrinsicPolicy::Mask)
            {
                const auto allowed = bundle::detail::groupMask(options, image.calibrationGroupId);
                for (std::size_t i = 0; i < allowed.size(); ++i)
                    c.effectiveIntrinsicMask[i] &= allowed[i];
            }
        }
        auto& g = groups[{c.componentId, image.calibrationGroupId}];
        auto& r = g.report;
        const auto& rotation = c.pose->cameraToWorldRotation;
        const Vec axis{rotation[2], rotation[5], rotation[8]};
        if (r.imageIds.empty())
        {
            r.componentId = c.componentId;
            r.groupId = image.calibrationGroupId;
            r.effectiveIntrinsicMask = c.effectiveIntrinsicMask;
            r.initialCalibration = before->pinholeDefinition().calibration();
            r.finalCalibration = after->pinholeDefinition().calibration();
            r.source = FocalSource::Provided;
            r.initialFocalPixels = start;
            r.finalFocalPixels = final;
            r.relativeDrift = drift;
            g.axis = axis;
        }
        const auto dot = std::inner_product(axis.begin(), axis.end(), g.axis.begin(), 0.0);
        r.maxAxisDeviationDegrees = std::max(r.maxAxisDeviationDegrees,
            std::acos(std::clamp(dot, -1.0, 1.0)) * 180 / std::numbers::pi);
        r.imageIds.push_back(c.imageId);
        g.parallax.push_back(support.at(c.imageId)->medianParallaxDegrees);
        if (!std::isfinite(drift) || std::abs(drift) > options.quality.maximumRelativeFocalDrift)
        {
            result.quality.accepted = false;
            result.quality.rejectionReasons.emplace_back("focal_drift_exceeded_image_" + std::to_string(c.imageId));
        }
    }
    result.calibrationGroups.clear();
    for (auto& [key, g] : groups)
    {
        auto& r = g.report;
        std::sort(g.parallax.begin(), g.parallax.end());
        const auto n = g.parallax.size();
        r.medianParallaxDegrees = 0.5 * (g.parallax[(n - 1) / 2] + g.parallax[n / 2]);
        const auto& cloud = structure[r.componentId];
        r.thicknessRatio = cloud.ratio();

        // These are conservative warning indicators, not an uncertainty estimate.
        // Pixel residuals alone are deliberately not a positive calibration signal.
        r.confidence = FocalConfidence::Conditional;
        if (n < 4) weak(r, "few_views");
        if (r.medianParallaxDegrees < 1.0) weak(r, "short_baseline");
        if (r.maxAxisDeviationDegrees < 2.0) weak(r, "near_parallel_axes");
        if (cloud.count < 10) weak(r, "few_landmarks");
        else if (r.thicknessRatio < 0.01) weak(r, "near_planar");
        if (r.confidence == FocalConfidence::Low)
            r.observability = FocalObservability::Weak;
        if (std::abs(r.relativeDrift) > 0.2) weak(r, "large_focal_change");
        checkDistortion(r);
        if (result.components.size() > 1) weak(r, "independent_components");
        if (result.quality.registeredCameras < input.images.size()) weak(r, "partial_registration");
        if (!result.quality.accepted) weak(r, "quality_rejected");
        result.calibrationGroups.push_back(std::move(r));
    }
}

void includePhotoEvidence(Result& result, FocalSource source, std::size_t consensusPairs)
{
    for (auto& r : result.calibrationGroups)
        photoEvidence(r, source, consensusPairs);
    for (auto& attempt : result.attempts)
        for (auto& r : attempt.calibrationGroups)
            photoEvidence(r, source, consensusPairs);
}
} // namespace plasfm::detail
