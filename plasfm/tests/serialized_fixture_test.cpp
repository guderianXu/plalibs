#include "plasfm/sfm.hpp"
#include "metashape_alignment.hpp"

#include <placamera/camera_baseline.h>
#include <placamera/frame_camera.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <optional>
#include <set>
#include <vector>

#ifndef PLASFM_TEST_DATA_DIR
#error "PLASFM_TEST_DATA_DIR must point at the serialized fixture directory"
#endif

namespace
{

std::vector<std::string> split(const std::string& line)
{
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while (std::getline(stream, field, '\t'))
    {
        if (field.size() >= 2 && field.front() == '"' && field.back() == '"')
        {
            field = field.substr(1, field.size() - 2);
        }
        fields.push_back(std::move(field));
    }
    return fields;
}

std::vector<std::vector<std::string>> readTsv(const std::string& path)
{
    std::ifstream input(path);
    std::vector<std::vector<std::string>> rows;
    std::string line;
    if (!input || !std::getline(input, line))
    {
        return rows;
    }
    while (std::getline(input, line))
    {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (!line.empty())
        {
            rows.push_back(split(line));
        }
    }
    return rows;
}

double value(const std::vector<std::string>& row, std::size_t index)
{
    return std::stod(row.at(index));
}

std::optional<double> squaredReprojectionError(const placamera::RasterModel& camera,
                                               const placamera::GroundCoordinate& point,
                                               const plasfm::Observation& observation)
{
    const auto projection = camera.groundToImage(point);
    if (!projection)
    {
        return std::nullopt;
    }
    const auto& pixel = projection.value().image;
    const double dx = pixel.sample - observation.pixel.sample;
    const double dy = pixel.line - observation.pixel.line;
    const double squaredError = dx * dx + dy * dy;
    return std::isfinite(squaredError) ? std::optional{squaredError} : std::nullopt;
}

int fail(const char* message)
{
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc == 3 && std::string(argv[1]) == "--compare-raw")
        return compareRawMetashape(argv[2]);
    if (argc > 3 || (argc > 1 && std::string(argv[1]) != "--compare-metashape"))
        return fail("expected --compare-raw result.tsv, --compare-metashape [output-directory] or no arguments");
    const std::string root = std::string(PLASFM_TEST_DATA_DIR) + "/adaptive_assembled_subset/";
    const auto cameraRows = readTsv(root + "input_cameras.tsv");
    const auto observationRows = readTsv(root + "input_observations.tsv");
    const auto pointRows = readTsv(root + "input_points.tsv");
    if (cameraRows.size() != 6 || observationRows.size() != 98 || pointRows.size() != 30)
    {
        return fail("unexpected source camera, observation or point count");
    }

    const placamera::FrameId frame{"serialized-adaptive-frame"};
    const placamera::FrameIntrinsics intrinsics{700.0, 700.0, 400.0, 300.0};
    placamera::BrownConradyDistortion distortion;
    distortion.radialK1 = -0.20387329250578598;
    const auto definition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"serialized-adaptive-definition"}, intrinsics, distortion,
        placamera::PixelConvention::PixelCenter, frame);

    plasfm::Problem problem;
    for (const auto& row : cameraRows)
    {
        const plasfm::EntityId imageId = static_cast<plasfm::EntityId>(std::stoull(row.at(0))) + 1;
        // The table stores world-to-camera rotations. PlaCamera takes camera-to-world.
        const placamera::RotationMatrix rotation{{value(row, 1), value(row, 4), value(row, 7),
                                                   value(row, 2), value(row, 5), value(row, 8),
                                                   value(row, 3), value(row, 6), value(row, 9)}};
        const placamera::Pose pose = placamera::Pose::create(
            frame, {value(row, 10), value(row, 11), value(row, 12)}, rotation);
        const auto camera = std::make_shared<const placamera::FramePinholeModel>(
            placamera::FramePinholeModel::create(
                placamera::CameraInstanceId{"serialized-instance-" + std::to_string(imageId)},
                placamera::ImageId{"serialized-image-" + std::to_string(imageId)}, definition,
                placamera::ImageSize{800, 600}, pose));
        problem.images.push_back({imageId, camera->imageId(), camera});
    }

    // The point table checks the interpretation of the recorded camera poses.
    // Only the recorded measurements enter the reconstruction below.
    std::map<plasfm::EntityId, placamera::GroundCoordinate> referencePoints;
    for (const auto& row : pointRows)
    {
        const placamera::GroundCoordinate point{frame, {value(row, 1), value(row, 2), value(row, 3)}};
        if (!referencePoints.emplace(std::stoull(row.at(0)), point).second)
        {
            return fail("duplicate reference point ID");
        }
    }

    std::map<plasfm::EntityId, std::vector<plasfm::Observation>> tracksByRecord;
    std::set<std::pair<plasfm::EntityId, plasfm::EntityId>> observedRecordImages;
    double referenceSquaredError = 0.0;
    problem.observations.reserve(observationRows.size());
    for (const auto& row : observationRows)
    {
        const plasfm::Observation observation{
            std::stoull(row.at(0)), std::stoull(row.at(3)) + 1, std::stoull(row.at(1)),
            {value(row, 4), value(row, 5)}, value(row, 6), std::nullopt};
        const auto image = std::find_if(problem.images.begin(), problem.images.end(),
                                        [&](const auto& item) { return item.id == observation.imageId; });
        const auto point = referencePoints.find(observation.trackId);
        if (image == problem.images.end() || point == referencePoints.end() ||
            !observedRecordImages.emplace(observation.trackId, observation.imageId).second)
        {
            return fail("observation has an unknown camera or point, or duplicates a point-camera measurement");
        }
        const auto error = squaredReprojectionError(*image->camera, point->second, observation);
        if (!error)
        {
            return fail("recorded camera cannot project its recorded point");
        }
        referenceSquaredError += *error;
        tracksByRecord[observation.trackId].push_back(observation);
        problem.observations.push_back(observation);
    }
    const double referenceRms = std::sqrt(referenceSquaredError / observationRows.size());
    if (referenceRms > 1.5)
    {
        std::cerr << "reference reprojection RMS: " << referenceRms << " px\n";
        return fail("recorded cameras and points do not reproduce the measured pixels");
    }

    // Erase the reference extrinsics before SfM. A copied input pose must
    // never count as an independently registered view.
    const auto unknownPose = placamera::Pose::create(
        frame, {0.0, 0.0, 0.0}, {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0});
    for (auto& image : problem.images)
    {
        const auto& camera = dynamic_cast<const placamera::FramePinholeModel&>(*image.camera);
        image.camera = std::make_shared<const placamera::FramePinholeModel>(
            camera.withPose(camera.instanceId(), unknownPose));
    }

    std::map<plasfm::EntityId, std::vector<plasfm::EntityId>> expectedTracks;
    for (const auto& entry : tracksByRecord)
    {
        std::vector<plasfm::EntityId> ids;
        for (const auto& observation : entry.second)
        {
            ids.push_back(observation.id);
        }
        std::sort(ids.begin(), ids.end());
        if (ids.size() < 2 || !expectedTracks.emplace(ids.front(), ids).second)
        {
            return fail("expected distinct tracks with at least two measured views");
        }
    }
    if (expectedTracks.size() != referencePoints.size())
    {
        return fail("reference points and observed records differ");
    }

    plasfm::EntityId pairId = 100000;
    plasfm::EntityId matchId = 200000;
    for (std::size_t first = 0; first < problem.images.size(); ++first)
    {
        for (std::size_t second = first + 1; second < problem.images.size(); ++second)
        {
            plasfm::VerifiedPair pair;
            pair.id = pairId++;
            pair.firstImageId = problem.images[first].id;
            pair.secondImageId = problem.images[second].id;
            for (const auto& entry : tracksByRecord)
            {
                const auto& track = entry.second;
                const auto firstObservation = std::find_if(
                    track.begin(), track.end(), [&](const plasfm::Observation& observation) {
                        return observation.imageId == pair.firstImageId;
                    });
                const auto secondObservation = std::find_if(
                    track.begin(), track.end(), [&](const plasfm::Observation& observation) {
                        return observation.imageId == pair.secondImageId;
                    });
                if (firstObservation != track.end() && secondObservation != track.end())
                {
                    pair.inliers.push_back({matchId++, firstObservation->id, secondObservation->id});
                }
            }
            if (!pair.inliers.empty())
            {
                problem.verifiedPairs.push_back(std::move(pair));
            }
        }
    }

    plasfm::Options options;
    options.bundleMaxIterations = 12;
    options.threadCount = 1;
    const plasfm::Result result = plasfm::run(problem, options);
    const auto selectedPair = std::find_if(problem.verifiedPairs.begin(), problem.verifiedPairs.end(),
        [&](const auto& pair) { return result.initialPairId == pair.id; });
    std::map<plasfm::EntityId, const placamera::RasterModel*> registered;
    std::set<plasfm::EntityId> cameraIds;
    for (const auto& camera : result.cameras)
    {
        if (!cameraIds.insert(camera.imageId).second ||
            std::none_of(problem.images.begin(), problem.images.end(),
                         [&](const auto& image) { return image.id == camera.imageId; }))
        {
            return fail("unexpected published camera ID");
        }
        if (camera.registered)
        {
            if (!camera.model || !camera.pose)
            {
                return fail("registered camera is missing its published model or pose");
            }
            registered.emplace(camera.imageId, camera.model.get());
        }
    }
    const bool reportedIncomplete = std::any_of(
        result.diagnostics.begin(), result.diagnostics.end(), [](const plasfm::Diagnostic& diagnostic) {
            return diagnostic.code == "incremental_registration_incomplete";
        });
    if (!result.succeeded() || registered.size() != 6 || reportedIncomplete ||
        result.cameras.size() != problem.images.size() || selectedPair == problem.verifiedPairs.end() ||
        selectedPair->inliers.size() < 5 || !registered.contains(selectedPair->firstImageId) ||
        !registered.contains(selectedPair->secondImageId) || result.points.size() != 30)
    {
        std::cerr << "status=" << static_cast<int>(result.status)
                  << " pair=" << result.initialPairId.value_or(0)
                  << " registered=" << registered.size() << " points=" << result.points.size() << '\n';
        for (const auto& diagnostic : result.diagnostics)
        {
            std::cerr << diagnostic.code << ": " << diagnostic.message << '\n';
        }
        return fail("unexpected raw-observation reconstruction result");
    }

    std::set<plasfm::EntityId> trackIds;
    const auto cameraCenter = [&](plasfm::EntityId imageId) {
        return dynamic_cast<const placamera::FramePinholeModel&>(*registered.at(imageId)).pose().center;
    };
    const auto anchor = cameraCenter(selectedPair->firstImageId);
    const auto scale = cameraCenter(selectedPair->secondImageId);
    if (std::hypot(anchor[0], anchor[1], anchor[2]) > 1.0e-9 ||
        std::abs(std::hypot(scale[0], scale[1], scale[2]) - 1.0) > 1.0e-6)
    {
        return fail("incremental adjustment changed the anchor or unit baseline");
    }
    for (const auto& track : result.tracks)
    {
        const auto expectedTrack = expectedTracks.find(track.id);
        auto ids = track.observationIds;
        std::sort(ids.begin(), ids.end());
        if (!trackIds.insert(track.id).second || expectedTrack == expectedTracks.end() ||
            ids != expectedTrack->second)
        {
            return fail("published track differs from its original observation membership");
        }
    }
    if (trackIds.size() != expectedTracks.size())
    {
        return fail("some original tracks were not published");
    }

    std::map<plasfm::EntityId, const plasfm::Observation*> observationsById;
    for (const auto& observation : problem.observations)
    {
        observationsById.emplace(observation.id, &observation);
    }

    std::set<plasfm::EntityId> pointIds;
    std::map<plasfm::EntityId, std::size_t> support;
    std::map<plasfm::EntityId, double> imageSquaredError;
    std::map<plasfm::EntityId, std::size_t> imageMeasurements;
    double squaredError = 0.0;
    double minimumParallax = 90.0;
    double maxError = 0.0;
    std::size_t checkedObservations = 0;
    for (const auto& point : result.points)
    {
        const auto expectedTrack = expectedTracks.find(point.id);
        auto ids = point.observationIds;
        std::sort(ids.begin(), ids.end());
        if (!pointIds.insert(point.id).second || expectedTrack == expectedTracks.end() ||
            ids != expectedTrack->second)
        {
            return fail("published point contains unexpected or duplicate observations");
        }
        // Low reprojection error alone can hide a point escaping to infinity.
        double widestAngle = 0.0;
        std::vector<const placamera::FramePinholeModel*> views;
        for (const auto id : expectedTrack->second)
        {
            const auto& observation = *observationsById.at(id);
            const auto& camera = dynamic_cast<const placamera::FramePinholeModel&>(
                *registered.at(observation.imageId));
            for (const auto* other : views)
            {
                const auto baseline = placamera::CameraBaseline::evaluate(*other, camera, point.position.position);
                if (!baseline.isPointInFrontOfBothCameras())
                    return fail("a reconstructed point is behind a measured view");
                const double angle = baseline.triangulationAngleDeg().value_or(0.0);
                widestAngle = std::max(widestAngle, std::min(angle, 180.0 - angle));
            }
            views.push_back(&camera);
            const auto error = squaredReprojectionError(camera, point.position, observation);
            if (!error)
            {
                return fail("published point cannot be reprojected in a registered view");
            }
            squaredError += *error;
            maxError = std::max(maxError, std::sqrt(*error));
            imageSquaredError[observation.imageId] += *error;
            ++imageMeasurements[observation.imageId];
            if (*error <= 4.0)
                ++support[observation.imageId];
            ++checkedObservations;
        }
        minimumParallax = std::min(minimumParallax, widestAngle);
    }
    double maxImageRms = 0.0;
    for (const auto& image : problem.images)
    {
        if (support[image.id] < 4)
            return fail("a registered camera lacks four measurements within two pixels");
        maxImageRms = std::max(maxImageRms, std::sqrt(imageSquaredError[image.id] / imageMeasurements[image.id]));
    }
    const double rms = std::sqrt(squaredError / checkedObservations);
    std::cout << "initial_pair=" << *result.initialPairId << " registered=" << registered.size()
              << " tracks=" << trackIds.size() << " points=" << pointIds.size()
              << " measured_views=" << checkedObservations << " reference_rms_px=" << referenceRms
              << " reconstruction_rms_px=" << rms << " max_image_rms_px=" << maxImageRms
              << " max_error_px=" << maxError << " min_parallax_deg=" << minimumParallax << '\n';
    if (checkedObservations != 98)
    {
        return fail("reconstruction must cover every recorded measurement");
    }
    if (minimumParallax < 1.0)
        return fail("a reconstructed point lacks a one-degree triangulation baseline");
    if (maxError > 2.0)
        return fail("a recorded measurement exceeds two pixels of reprojection error");
    auto permuted = problem;
    for (auto& pair : permuted.verifiedPairs)
        std::reverse(pair.inliers.begin(), pair.inliers.end());
    std::reverse(permuted.verifiedPairs.begin(), permuted.verifiedPairs.end());
    const auto reordered = plasfm::run(permuted, options);
    if (!reordered.succeeded() || reordered.initialPairId != result.initialPairId ||
        reordered.cameras.size() != result.cameras.size() || reordered.points.size() != result.points.size())
        return fail("the order of verified matches changed the reconstruction");
    for (std::size_t i = 0; i < result.cameras.size(); ++i)
    {
        const auto& a = result.cameras[i];
        const auto& b = reordered.cameras[i];
        if (!b.registered || !b.pose || b.imageId != a.imageId ||
            b.pose->center != a.pose->center ||
            b.pose->cameraToWorldRotation != a.pose->cameraToWorldRotation)
            return fail("the order of verified matches changed a camera pose");
    }
    for (std::size_t i = 0; i < result.points.size(); ++i)
        if (result.points[i].id != reordered.points[i].id ||
            result.points[i].position.position != reordered.points[i].position.position)
            return fail("the order of verified matches changed a reconstructed point");
    if (!(maxImageRms <= 1.0))
        return fail("a registered camera exceeds one pixel RMS");
    if (!(rms <= 0.5))
        return fail("reconstruction RMS exceeds half a pixel");
    if (argc > 1)
        return compareMetashape(problem, result, *selectedPair, argc > 2 ? argv[2] : "");
    return 0;
}
