#include "photo_export.hpp"

#include <placamera/frame_camera.h>

#include <algorithm>
#include <cmath>
#include <set>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>

namespace plasfm::tools
{
namespace fs = std::filesystem;

const char* focalSource(FocalSource source)
{
    switch (source)
    {
    case FocalSource::Provided: return "provided";
    case FocalSource::Geometry: return "geometry";
    case FocalSource::DiagonalPrior: return "diagonal_prior";
    default: return "unavailable";
    }
}

static std::ofstream table(const fs::path& path, const char* header)
{
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path);
    out << std::setprecision(17) << header << '\n';
    return out;
}

const char* statusName(Status status)
{
    switch (status)
    {
    case Status::Success: return "Success";
    case Status::PartialSuccess: return "PartialSuccess";
    case Status::QualityRejected: return "QualityRejected";
    case Status::InvalidInput: return "InvalidInput";
    case Status::UnsupportedCameraModel: return "UnsupportedCameraModel";
    case Status::Cancelled: return "Cancelled";
    case Status::NotImplemented: return "NotImplemented";
    default: return "Failed";
    }
}

static std::string filename(const Photo& photo)
{
    const auto bytes = photo.path.filename().u8string();
    std::string name(bytes.begin(), bytes.end());
    for (auto& c : name)
        if (c == '\t' || c == '\r' || c == '\n') c = ' ';
    return name;
}

static const char* methodName(AttemptMethod method)
{
    switch (method)
    {
    case AttemptMethod::Original: return "verified_pairs";
    case AttemptMethod::RobustPair: return "robust_pairs";
    case AttemptMethod::UnposedTracks: return "unposed_tracks";
    case AttemptMethod::KnownPoses: return "input_poses";
    case AttemptMethod::RobustTracks: return "robust_tracks";
    case AttemptMethod::Components: return "components";
    }
    return "unknown";
}

static const char* registrationStage(RegistrationStage stage)
{
    switch (stage)
    {
    case RegistrationStage::Correspondences: return "correspondences";
    case RegistrationStage::Triangulation: return "triangulation";
    case RegistrationStage::Resection: return "resection";
    case RegistrationStage::BundleAdjustment: return "bundle";
    case RegistrationStage::Quality: return "quality";
    default: return "initialization";
    }
}

static void exportFailures(const fs::path& output, const Result& result, std::span<const Photo> photos)
{
    constexpr auto fields =
        "image_id_1based\tfilename\tstage\treason\traw_2d_3d\tindependent_2d_3d\tminimum\tpnp_attempted"
        "\tgeometric_inliers\tpositive_depth\tfinal_shared_tracks\tneighbor_ids_1based\tneighbor_filenames"
        "\tneighbor_shared_tracks\tneighbor_registered\tseed_partner_id_1based\tseed_matches\tseed_partner_filename";
    auto final = table(output / "registration.tsv", fields);
    const std::string header = std::string("attempt\tcomponent\t") + fields;
    auto history = table(output / "attempt_failures.tsv", header.c_str());
    const auto row = [&](std::ostream& out, const RegistrationFailure& f, bool log) {
        const auto name = filename(photos[f.imageId - 1]);
        const auto stage = registrationStage(f.stage);
        if (log)
            std::cout << "registration_failure image_id_1based=" << f.imageId << " filename=" << name
                      << " stage=" << stage << " reason=" << f.reason << " suggested_neighbors=";
        out << f.imageId << '\t' << name << '\t' << stage << '\t' << f.reason << '\t'
            << f.rawCorrespondences << '\t' << f.independentCorrespondences << '\t'
            << f.minimumCorrespondences << '\t' << f.resectionAttempted << '\t';
        if (f.resectionAttempted || f.seedPartnerId) out << f.geometricInliers;
        out << '\t';
        if (f.resectionAttempted || f.seedPartnerId) out << f.positiveDepth;
        out << '\t' << f.finalSharedTracks << '\t';
        std::string names, support, registered;
        for (const auto& n : f.neighbors)
        {
            if (!names.empty())
            {
                out << ',';
                names += ',';
                support += ',';
                registered += ',';
                if (log) std::cout << ',';
            }
            out << n.imageId;
            names += filename(photos[n.imageId - 1]);
            support += std::to_string(n.sharedTracks);
            registered += n.registered ? '1' : '0';
            if (log) std::cout << n.imageId << '(' << n.sharedTracks << ')';
        }
        out << '\t' << names << '\t' << support << '\t' << registered << '\t';
        if (f.seedPartnerId) out << *f.seedPartnerId;
        out << '\t' << f.seedMatches << '\t';
        if (f.seedPartnerId) out << filename(photos[*f.seedPartnerId - 1]);
        out << '\n';
        if (log) std::cout << '\n';
    };
    for (const auto& f : result.registrationFailures)
        row(final, f, true);
    for (std::size_t i = 0; i < result.attempts.size(); ++i)
        for (const auto& f : result.attempts[i].registrationFailures)
        {
            history << i + 1 << '\t' << result.attempts[i].componentId.value_or(0) << '\t';
            row(history, f, false);
        }
    final.close();
    history.close();
}

void exportDiagnostics(const fs::path& output, const PhotoResult& run, std::span<const Photo> photos)
{
    fs::create_directories(output);
    const auto& result = run.reconstruction;
    auto groups = table(output / "calibration_groups.tsv",
        "component\tgroup\tsource\tconfidence\tobservability\tinitial_f_px\tfinal_f_px\trelative_drift"
        "\tmask\tdistortion_released\tmedian_parallax_deg\taxis_deviation_deg\tthickness_ratio\treasons"
        "\tfx\tfy\tcx\tcy\tskew\tk1\tk2\tk3\tk4\tp1_metashape\tp2_metashape\tp3\tp4\tlimit_mask");
    for (const auto& r : result.calibrationGroups)
    {
        const char* confidence = r.confidence == FocalConfidence::Low ? "low" :
            r.confidence == FocalConfidence::Supported ? "supported" :
            r.confidence == FocalConfidence::Conditional ? "conditional" : "unavailable";
        const char* geometry = r.observability == FocalObservability::Weak ? "weak" :
            r.observability == FocalObservability::Supported ? "supported" : "not_tested";
        std::string mask, limits, reasons;
        for (bool b : r.effectiveIntrinsicMask)
            mask += b ? '1' : '0';
        for (bool b : r.atLimitMask)
            limits += b ? '1' : '0';
        for (const auto& reason : r.reasons)
            reasons += (reasons.empty() ? "" : ",") + reason;
        groups << r.componentId << '\t' << r.groupId << '\t' << focalSource(r.source) << '\t'
               << confidence << '\t' << geometry << '\t' << r.initialFocalPixels << '\t'
               << r.finalFocalPixels << '\t' << r.relativeDrift << '\t' << mask << '\t'
               << r.distortionReleased << '\t' << r.medianParallaxDegrees << '\t'
               << r.maxAxisDeviationDegrees << '\t' << r.thicknessRatio << '\t' << reasons;
        const auto& k = r.finalCalibration;
        for (double x : {k.f + k.b1, k.f, k.cx, k.cy, k.b2, k.k1, k.k2, k.k3, k.k4, k.p1, k.p2, k.p3, k.p4})
            groups << '\t' << x;
        groups << '\t' << limits << '\n';
        std::cout << "calibration component=" << r.componentId << " group=" << r.groupId
                  << " confidence=" << confidence << " geometry=" << geometry
                  << " final_f_px=" << r.finalFocalPixels << " relative_drift=" << r.relativeDrift
                  << " mask=" << mask << " limit_mask=" << limits << " reasons=" << reasons << '\n';
    }
    groups.close();
    auto components = table(output / "components.tsv", "component\timage_id_1based\tfilename");
    for (const auto& camera : result.cameras)
        if (camera.registered)
            components << camera.componentId << '\t' << camera.imageId << '\t'
                       << filename(photos[camera.imageId - 1]) << '\n';
    exportFailures(output, result, photos);
    auto merges = table(output / "component_merges.tsv",
        "target_component\tsource_component\tshared_tracks\treliable_pairs\tinliers\taccepted\treason"
        "\tforward_image_id_1based\treverse_image_id_1based\tforward_inliers\treverse_inliers\tholdout_tracks\tholdout_inliers"
        "\tforward_correspondences\treverse_correspondences\tforward_tested\tforward_passed\treverse_tested\treverse_passed"
        "\tforward_filename\treverse_filename");
    for (const auto& m : result.componentMerges)
    {
        merges << m.targetId << '\t' << m.sourceId << '\t' << m.sharedTracks << '\t' << m.reliablePairs
               << '\t' << m.inliers << '\t' << m.accepted << '\t' << m.reason << '\t';
        if (m.forwardImageId) merges << *m.forwardImageId;
        merges << '\t';
        if (m.reverseImageId) merges << *m.reverseImageId;
        merges << '\t' << m.forwardInliers
               << '\t' << m.reverseInliers << '\t' << m.holdoutTracks << '\t' << m.holdoutInliers
               << '\t' << m.forwardCorrespondences << '\t' << m.reverseCorrespondences;
        for (int i = 0; i < 2; ++i)
            merges << '\t' << m.holdoutTestedBySide[i] << '\t' << m.holdoutPassedBySide[i];
        merges << '\t';
        if (m.forwardImageId) merges << filename(photos[*m.forwardImageId - 1]);
        merges << '\t';
        if (m.reverseImageId) merges << filename(photos[*m.reverseImageId - 1]);
        merges << '\n';
    }
    merges.close();
    auto attempts = table(output / "attempts.tsv",
        "attempt\tcomponent\tstatus\tselected\tretry\telapsed_s\tstage\tcalls\titems\titerations\tseconds\tlongest_s"
        "\tmethod\tregistered\tpoints\tpoint_mean_px\trms_px\tseed_ids_1based\tseed_filenames");
    std::size_t index = 0;
    for (const auto& a : result.attempts)
    {
        ++index;
        const auto& w = a.work;
        const auto row = [&](const char* name, const StageWork& s) {
            attempts << index << '\t' << a.componentId.value_or(0) << '\t' << statusName(a.status) << '\t'
                     << a.selected << '\t' << w.retry << '\t' << w.elapsedSeconds << '\t' << name << '\t'
                     << s.calls << '\t' << s.items << '\t' << s.iterations << '\t' << s.seconds << '\t'
                     << s.longestSeconds << '\t' << methodName(a.method) << '\t' << a.quality.registeredCameras
                     << '\t' << a.quality.points << '\t' << a.quality.pointMeanPixels << '\t' << a.quality.rmsPixels << '\t';
            if (a.initialImageIds)
            {
                const auto [first, second] = *a.initialImageIds;
                attempts << first << ',' << second << '\t' << filename(photos[first - 1]) << ','
                         << filename(photos[second - 1]);
            }
            else attempts << '\t';
            attempts << '\n';
        };
        row("initial_pairs", w.initialPairs);
        row("resections", w.resections);
        row("structure", w.structure);
        row("trial_ba", w.trialBundle);
        row("growth_ba", w.growthBundle);
        row("local_ba", w.localBundle);
        row("final_ba", w.finalBundle);
        if (w.componentMerges.calls) row("component_merge", w.componentMerges);
    }
    components.close();
    attempts.close();
}

static void exportGeometry(const fs::path& output, const Result& result,
                           const std::map<EntityId, const Observation*>& measurements,
                           const ComponentResult* component)
{
    fs::create_directories(output);
    auto assembled = table(output / "assembled.tsv", "record");
    std::set<EntityId> members;
    if (component)
        members.insert(component->pointIds.begin(), component->pointIds.end());
    for (auto id : result.assembledTrackIds)
        if (!component || members.erase(id))
            assembled << id - 1 << '\n';
    auto cameras = table(output / "cameras.tsv",
        "image\tcx\tcy\tcz\trcw00\trcw01\trcw02\trcw10\trcw11\trcw12\trcw20\trcw21\trcw22"
        "\twidth\theight\tf\tppx\tppy\tk1\tk2\tk3\tp1\tp2");
    std::map<EntityId, placamera::RasterModelPtr> models;
    for (const auto& camera : result.cameras)
    {
        if (!camera.registered || !camera.pose || (component && camera.componentId != component->id))
            continue;
        models.emplace(camera.imageId, camera.model);
        const auto& model = dynamic_cast<const placamera::FramePinholeModel&>(*camera.model);
        const auto& intr = model.pinholeDefinition().intrinsics();
        const auto& dist = model.pinholeDefinition().distortion();
        cameras << camera.imageId - 1;
        for (double v : camera.pose->center)
            cameras << '\t' << v;
        for (double v : camera.pose->cameraToWorldRotation)
            cameras << '\t' << v;
        cameras << '\t' << model.imageSize().samples << '\t' << model.imageSize().lines
                << '\t' << intr.focalX << '\t' << intr.principalX << '\t' << intr.principalY
                << '\t' << dist.radialK1 << '\t' << dist.radialK2 << '\t' << dist.radialK3
                << '\t' << dist.tangentialP1 << '\t' << dist.tangentialP2 << '\n';
    }
    auto points = table(output / "points.tsv", "record\tx\ty\tz");
    auto projections = table(output / "projections.tsv", "observation\trecord\timage\tx\ty\terror");
    for (const auto& point : result.points)
    {
        if (component && point.componentId != component->id)
            continue;
        points << point.id - 1;
        for (double v : point.position.position)
            points << '\t' << v;
        points << '\n';
        for (const auto id : point.observationIds)
        {
            const auto& o = *measurements.at(id);
            const auto projection = models.at(o.imageId)->groundToImage(point.position);
            if (!projection || o.trackId != point.id)
                throw std::runtime_error("invalid published projection");
            const auto& xy = projection.value().image;
            const auto error = std::hypot(xy.sample - o.pixel.sample, xy.line - o.pixel.line);
            projections << id - 1 << '\t' << point.id - 1 << '\t' << o.imageId - 1 << '\t'
                        << xy.sample << '\t' << xy.line << '\t' << error << '\n';
        }
    }
    for (auto* file : {&assembled, &cameras, &points, &projections})
        file->close();
}

void exportPhotos(const fs::path& output, const PhotoResult& run)
{
    fs::create_directories(output);
    const auto& result = run.reconstruction;
    const auto& init = run.calibration;
    auto calibration = table(output / "calibration.tsv",
        "source\tinitial_f_px\ttested_pairs\tdegenerate_pairs\tinformative_pairs\tconsensus_pairs");
    calibration << focalSource(init.source) << '\t' << init.initialFocalPixels << '\t' << init.testedPairs
                << '\t' << init.degeneratePairs << '\t' << init.informativePairs << '\t' << init.consensusPairs << '\n';
    calibration.close();
    auto features = table(output / "features.tsv", "image\tseeds\tdetail");
    for (std::size_t i = 0; i < run.features.size(); ++i)
        features << i << '\t' << run.features[i].seeds << '\t' << run.features[i].detail << '\n';
    auto pairs = table(output / "pairs.tsv", "first\tsecond\tseeds\tcandidates\tretained");
    for (const auto& pair : run.pairs)
        pairs << pair.first - 1 << '\t' << pair.second - 1 << '\t' << pair.seeds << '\t'
              << pair.candidates << '\t' << pair.retained << '\n';
    auto obs = table(output / "observations.tsv", "observation\trecord\timage\tx\ty\tscale");
    std::map<EntityId, const Observation*> measurements;
    for (const auto& track : run.input.tracks)
        for (const auto& o : track.observations)
        {
            measurements.emplace(o.id, &o);
            obs << o.id - 1 << '\t' << track.id - 1 << '\t' << o.imageId - 1 << '\t'
                << o.pixel.sample << '\t' << o.pixel.line << '\t' << o.scale << '\n';
        }
    for (auto* file : {&features, &pairs, &obs})
        file->close();
    // Only the four geometry tables depend on the local frame. Observation
    // membership is global, even when a track occurs in more than one gauge.
    if (result.components.size() > 1)
    {
        for (const auto& component : result.components)
            exportGeometry(output / ("component_" + std::to_string(component.id)), result, measurements, &component);
    }
    else
        exportGeometry(output, result, measurements, nullptr);
    const auto& q = result.quality;
    std::cout << "registered=" << q.registeredCameras << "/" << run.input.images.size()
              << " points=" << q.points << " projections=" << q.projections;
    if (q.projections)
        std::cout << " pixel_rms=" << std::setprecision(13) << q.rmsPixels;
    if (result.components.size() > 1)
        std::cout << " independent_components=" << result.components.size();
    std::cout << '\n';
}
} // namespace plasfm::tools
