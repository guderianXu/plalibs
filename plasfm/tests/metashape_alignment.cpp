#include "metashape_alignment.hpp"
#include "plasfm/bundle/frame_bundle.hpp"
#include "plasfm/components/sim3_fit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numbers>
#include <set>
#include <stdexcept>

namespace
{
using namespace plasfm;
using Poses = std::map<EntityId, placamera::Pose>;
using Points = std::map<EntityId, placamera::Vector3>;

const std::string root = std::string(PLASFM_TEST_DATA_DIR) + "/metashape_alignment/";

std::ifstream table(const char* name)
{
    std::ifstream input(root + name);
    std::string header;
    if (!std::getline(input, header))
        throw std::runtime_error(std::string("missing Metashape table ") + name);
    return input;
}

struct Geometry
{
    Poses cameras; // Source image index.
    Points points; // Original track record number.
};

Geometry readReference()
{
    Geometry ref;
    auto cameras = table("reference_cameras.tsv");
    EntityId id;
    placamera::Vector3 position;
    while (cameras >> id >> position[0] >> position[1] >> position[2])
    {
        placamera::RotationMatrix rotation{};
        for (double& entry : rotation)
            if (!(cameras >> entry))
                throw std::runtime_error("incomplete reference camera");
        ref.cameras.emplace(id, placamera::Pose::create(placamera::FrameId{"reference"}, position, rotation));
    }
    auto points = table("reference_points.tsv");
    while (points >> id >> position[0] >> position[1] >> position[2])
        ref.points.emplace(id, position);
    if (ref.cameras.size() != 6 || ref.points.size() != 417)
        throw std::runtime_error("invalid reference geometry");
    return ref;
}

double squaredDistance(const placamera::Vector3& a, const placamera::Vector3& b)
{
    double squared = 0.0;
    for (std::size_t i = 0; i < 3; ++i)
        squared += (a[i] - b[i]) * (a[i] - b[i]);
    return squared;
}

double rotationDegrees(const placamera::Pose& a, const placamera::Pose& b)
{
    // ||R1 - R2||_F = sqrt(8) sin(theta / 2), stable close to zero.
    double squared = 0.0;
    for (std::size_t i = 0; i < 9; ++i)
    {
        const double d = a.cameraToWorldRotation[i] - b.cameraToWorldRotation[i];
        squared += d * d;
    }
    return 360.0 / std::numbers::pi * std::asin(std::min(1.0, std::sqrt(squared / 8.0)));
}

struct Errors
{
    double centers, degrees, points, maxPoint;
    std::size_t matched;
};

Errors compare(const char* label, const Geometry& reconstruction, const Geometry& reference)
{
    std::vector<components::SimilarityCorrespondence> centers;
    for (const auto& [id, camera] : reconstruction.cameras)
        centers.push_back({id, camera.center, reference.cameras.at(id).center});
    const auto fit = components::fitSimilarity(centers);
    if (!fit.succeeded || centers.size() != reference.cameras.size())
        throw std::runtime_error("could not fit all six camera centers");

    double squaredDegrees = 0.0, squaredPoints = 0.0;
    for (const auto& [id, camera] : reconstruction.cameras)
    {
        const auto& target = reference.cameras.at(id);
        const auto aligned = fit.transform.applyPose(camera, target.frame);
        const double angle = rotationDegrees(aligned, target);
        squaredDegrees += angle * angle;
    }
    std::size_t matched = 0;
    double worst = 0.0;
    for (const auto& [id, point] : reconstruction.points)
    {
        const auto target = reference.points.find(id);
        if (target == reference.points.end())
            continue;
        const double error = squaredDistance(fit.transform.apply(point), target->second);
        squaredPoints += error;
        worst = std::max(worst, error);
        ++matched;
    }
    if (!matched)
        throw std::runtime_error("no common point records");
    Errors errors{fit.rms, std::sqrt(squaredDegrees / centers.size()),
                  std::sqrt(squaredPoints / matched), std::sqrt(worst), matched};
    std::cout << std::setprecision(10) << label << " scale=" << fit.transform.scale
              << " center_rmse=" << errors.centers << " rotation_rmse_deg=" << errors.degrees
              << " point_rmse=" << errors.points << " point_max=" << errors.maxPoint
              << " records=" << matched << '\n';
    return errors;
}

void exportGeometry(const std::string& path, const Geometry& geometry, double k1)
{
    if (path.empty())
        return;
    std::ofstream out(path);
    out << std::setprecision(17);
    for (const auto& [id, camera] : geometry.cameras)
    {
        out << "camera\t" << id;
        for (double x : camera.center)
            out << '\t' << x;
        for (double x : camera.cameraToWorldRotation)
            out << '\t' << x;
        out << '\t' << k1 << '\n';
    }
    for (const auto& [id, point] : geometry.points)
        out << "point\t" << id << '\t' << point[0] << '\t' << point[1] << '\t' << point[2] << '\n';
    if (!out)
        throw std::runtime_error("cannot write reconstruction");
}

} // namespace

int compareRawMetashape(const std::string& reconstructionPath)
{
    // A separate process reads the completed export. It never solves, and
    // needs neither the earlier seed reconstruction nor its BA membership.
    std::ifstream input(reconstructionPath);
    Geometry actual;
    std::string kind;
    EntityId id;
    placamera::Vector3 position;
    while (input >> kind >> id >> position[0] >> position[1] >> position[2])
    {
        if (kind == "camera")
        {
            placamera::RotationMatrix rotation{};
            for (auto& value : rotation)
                if (!(input >> value))
                    return 1;
            double k1;
            if (!(input >> k1) || !std::isfinite(k1) || !actual.cameras.emplace(id,
                    placamera::Pose::create(placamera::FrameId{"local"}, position, rotation)).second)
                return 1;
        }
        else if (kind != "point" || !actual.points.emplace(id, position).second)
            return 1;
    }
    if (!input.eof() || actual.cameras.size() != 6 || actual.points.empty())
        return 1;
    const auto reference = readReference();
    const auto errors = compare("raw_tracks", actual, reference);
    return actual.points.size() == reference.points.size() && errors.matched == reference.points.size() &&
        errors.centers < 1.0e-7 && errors.degrees < 1.0e-5 &&
        errors.points < 2.0e-5 && errors.maxPoint < 8.0e-5 ? 0 : 1;
}

int compareMetashape(const plasfm::Problem& input, const plasfm::Result& seed,
                     const plasfm::VerifiedPair& pair, const std::string& outputDirectory)
{
    Geometry small;
    std::map<EntityId, const Observation*> observations;
    for (const auto& obs : input.observations)
        observations.emplace(obs.id, &obs);
    for (const auto& camera : seed.cameras)
        small.cameras.emplace(camera.imageId - 1, *camera.pose);
    for (const auto& point : seed.points)
        small.points.emplace(observations.at(point.id)->trackId, point.position.position);
    if (!outputDirectory.empty())
        exportGeometry(outputDirectory + "/small.tsv", small,
                       dynamic_cast<const placamera::FramePinholeModel&>(*seed.cameras.front().model)
                           .pinholeDefinition().distortion().radialK1);

    // The two input sets describe feature measurements only. The inactive
    // tracks can be recovered once geometry improves, never in the first BA.
    std::map<EntityId, TrackInput> active, candidates;
    auto measurements = table("observations.tsv");
    EntityId id, source, image;
    double x, y, scale;
    std::set<EntityId> assisted;
    auto membership = table("assisted_tracks.tsv");
    while (membership >> source)
        assisted.insert(source);
    if (!membership.eof() || assisted.size() != 442)
        return 1;
    std::size_t seedCount = 0, initialCount = 0, measurementCount = 0;
    while (measurements >> id >> source >> image >> x >> y >> scale)
    {
        const bool initial = assisted.contains(source);
        if (id != measurementCount++)
            return 1;
        initialCount += initial;
        if (const auto found = observations.find(id); found != observations.end())
        {
            const auto* original = found->second;
            if (!initial || original->trackId != source || original->imageId != image + 1 ||
                original->pixel.sample != x || original->pixel.line != y || original->scale != scale)
                return 1;
            ++seedCount;
        }
        // The complete Metashape tables start at zero. Use nonzero IDs here.
        auto& track = (initial ? active : candidates)[source];
        track.id = source + 1;
        track.observations.push_back({id + 1, image + 1, track.id, {x, y}, scale, std::nullopt});
    }
    if (!measurements.eof() || active.size() != 442 || candidates.size() != 155 ||
        seedCount != 98 || initialCount != 958 || measurementCount != 1343)
        return 1;
    std::vector<TrackInput> initialTracks, deferred;
    for (const auto& entry : active)
        initialTracks.push_back(entry.second);
    for (const auto& entry : candidates)
        deferred.push_back(entry.second);
    std::vector<ImageInput> images = input.images;
    bundle::FrameBundleOptions options;
    for (std::size_t i = 0; i < images.size(); ++i)
    {
        if (seed.cameras[i].imageId != images[i].id || !seed.cameras[i].registered)
            return 1;
        images[i].camera = seed.cameras[i].model;
        if (images[i].id == pair.firstImageId)
            options.anchorCameraIndex = i;
        if (images[i].id == pair.secondImageId)
            options.scaleCameraIndex = i;
    }
    for (const auto& [sourceId, position] : small.points)
        options.pointSeeds.push_back({sourceId + 1, position});
    options.maxIterations = 40;
    options.refineScaleCameraPose = true;
    // The incoming calibration has one estimated radial coefficient.
    plabundle::IntrinsicParameterMask previous{};
    previous[static_cast<std::size_t>(plabundle::IntrinsicParameter::RadialK1)] = true;
    options.adaptiveCalibrationMask = previous;
    const auto refined = bundle::refineFrameStructure(images, initialTracks, deferred, options);
    if (!refined.succeeded() || refined.cameras.size() != images.size())
    {
        for (const auto& d : refined.diagnostics)
            std::cerr << d.code << " " << d.message << '\n';
        return 1;
    }
    const double k1 = refined.cameras[0].distortion().radialK1;
    for (const auto& diagnostic : refined.diagnostics)
        if (diagnostic.code == "frame_structure_refreshed")
            std::cout << diagnostic.message << '\n';
    if (refined.committedCalibrationMask != previous)
        return 1;
    Geometry final;
    for (std::size_t i = 0; i < refined.cameras.size(); ++i)
    {
        const auto& camera = refined.cameras[i];
        const auto& intrinsics = camera.intrinsics();
        const auto& distortion = camera.distortion();
        if (intrinsics.focalX != 700.0 || intrinsics.focalY != 700.0 ||
            intrinsics.principalX != 400.0 || intrinsics.principalY != 300.0 ||
            distortion.radialK1 != k1 || distortion.radialK2 != 0.0 || distortion.radialK3 != 0.0 ||
            distortion.tangentialP1 != 0.0 || distortion.tangentialP2 != 0.0)
            return 1;
        final.cameras.emplace(images[i].id - 1, camera.pose());
    }
    std::size_t checked = 0;
    double squared = 0.0;
    for (const auto& point : refined.points)
    {
        const auto sourceId = point.id - 1;
        const auto& track = active.contains(sourceId) ? active.at(sourceId) : candidates.at(sourceId);
        if (!final.points.emplace(sourceId, point.position.position).second ||
            point.observationIds.size() != track.observations.size())
            return 1;
        for (const auto& obs : track.observations)
        {
            const auto& camera = refined.cameras.at(obs.imageId - 1);
            const auto pixel = camera.groundToImage(point.position);
            if (!pixel || std::find(point.observationIds.begin(), point.observationIds.end(), obs.id) ==
                              point.observationIds.end())
                return 1;
            const auto& projected = pixel.value().image;
            const double dx = projected.sample - obs.pixel.sample, dy = projected.line - obs.pixel.line;
            squared += dx * dx + dy * dy;
            ++checked;
        }
    }
    std::cout << std::setprecision(12) << "refined_k1=" << k1 << " points=" << final.points.size()
              << " observations=" << checked << " pixel_rms=" << std::sqrt(squared / checked) << '\n';
    const auto& anchor = final.cameras.at(pair.firstImageId - 1);
    const auto& scaleCamera = final.cameras.at(pair.secondImageId - 1);
    if (anchor.center != small.cameras.at(pair.firstImageId - 1).center ||
        anchor.cameraToWorldRotation != small.cameras.at(pair.firstImageId - 1).cameraToWorldRotation ||
        std::abs(squaredDistance(anchor.center, scaleCamera.center) - 1.0) > 1.0e-9)
    {
        std::cerr << "structure refinement changed the input reference frame or baseline\n";
        return 1;
    }
    if (!outputDirectory.empty())
        exportGeometry(outputDirectory + "/refined.tsv", final, k1);

    // Load the reference geometry only after solving both reconstructions.
    const auto reference = readReference();
    const auto reduced = compare("original_observations", small, reference);
    if (reduced.matched != 25 || !(reduced.centers < 0.58 && reduced.degrees < 24.0 && reduced.points < 74.5))
        return 1;
    const auto all = compare("expanded_observations", final, reference);
    Geometry originalRecords{final.cameras, {}};
    for (const auto& [recordId, point] : final.points)
        if (small.points.contains(recordId))
            originalRecords.points.emplace(recordId, point);
    const auto shared = compare("expanded_original_records", originalRecords, reference);
    if (checked != 894 || !(std::sqrt(squared / checked) < 0.5) ||
        final.points.size() != reference.points.size() || all.matched != reference.points.size() ||
        shared.matched != reduced.matched || !(all.centers < 1.0e-7 && all.degrees < 1.0e-5 &&
                                               all.points < 2.0e-5 && all.maxPoint < 8.0e-5 &&
                                               shared.points < 2.0e-5))
        return 1;
    return 0;
}
