#include "plasfm/sfm.hpp"

#include <placamera/frame_camera.h>

#include <algorithm>
#include <array>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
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

} // namespace

int main()
{
    const std::string root = std::string(PLASFM_TEST_DATA_DIR) + "/adaptive_assembled_subset/";
    const auto cameraRows = readTsv(root + "input_cameras.tsv");
    const auto observationRows = readTsv(root + "input_observations.tsv");
    const auto pointRows = readTsv(root + "input_points.tsv");
    if (cameraRows.size() < 3 || observationRows.size() < 15 || pointRows.size() < 10)
    {
        return 1;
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
        const placamera::RotationMatrix rotation{{value(row, 1), -value(row, 2), -value(row, 3),
                                                   value(row, 4), -value(row, 5), -value(row, 6),
                                                   value(row, 7), -value(row, 8), -value(row, 9)}};
        const placamera::Pose pose = placamera::Pose::create(
            frame, {value(row, 10), value(row, 11), value(row, 12)}, rotation);
        const auto camera = std::make_shared<const placamera::FramePinholeModel>(
            placamera::FramePinholeModel::create(
                placamera::CameraInstanceId{"serialized-instance-" + std::to_string(imageId)},
                placamera::ImageId{"serialized-image-" + std::to_string(imageId)}, definition,
                placamera::ImageSize{800, 600}, pose));
        problem.images.push_back({imageId, camera->imageId(), camera});
    }

    std::map<plasfm::EntityId, plasfm::TrackInput> tracks;
    plasfm::EntityId observationId = 1;
    for (const auto& row : pointRows)
    {
        if (row.size() < 4)
        {
            return 1;
        }
        const plasfm::EntityId trackId = static_cast<plasfm::EntityId>(std::stoull(row[0])) + 1;
        const placamera::GroundCoordinate point{
            frame, {value(row, 1), -value(row, 2), -value(row, 3)}};
        for (const plasfm::ImageInput& image : problem.images)
        {
            const auto projection = image.camera->groundToImage(point);
            if (!projection)
            {
                continue;
            }
            const plasfm::Observation observation{
                observationId++, image.id, trackId, projection.value().image, 1.0, std::nullopt};
            tracks[trackId].id = trackId;
            tracks[trackId].observations.push_back(observation);
            problem.observations.push_back(observation);
        }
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
            for (const auto& [trackId, track] : tracks)
            {
                const auto firstObservation = std::find_if(
                    track.observations.begin(), track.observations.end(), [&](const plasfm::Observation& observation) {
                        return observation.imageId == pair.firstImageId;
                    });
                const auto secondObservation = std::find_if(
                    track.observations.begin(), track.observations.end(), [&](const plasfm::Observation& observation) {
                        return observation.imageId == pair.secondImageId;
                    });
                if (firstObservation != track.observations.end() && secondObservation != track.observations.end())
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
    const auto registeredCameraCount = static_cast<std::size_t>(std::count_if(
        result.cameras.begin(), result.cameras.end(), [](const plasfm::CameraResult& camera) {
            return camera.registered;
        }));
    const bool complete = registeredCameraCount == problem.images.size();
    const plasfm::Status expected = complete ? plasfm::Status::Success : plasfm::Status::PartialSuccess;
    const bool reportedIncomplete = std::any_of(
        result.diagnostics.begin(), result.diagnostics.end(), [](const plasfm::Diagnostic& diagnostic) {
            return diagnostic.code == "incremental_registration_incomplete";
        });
    if (result.status != expected || result.succeeded() != complete || complete == reportedIncomplete ||
        result.cameras.size() != problem.images.size() || registeredCameraCount < 2 ||
        result.points.size() != pointRows.size() || !result.initialPairId)
    {
        return 1;
    }

    std::vector<plasfm::EntityId> pointIds;
    for (const auto& point : result.points)
    {
        pointIds.push_back(point.id);
    }
    // The graph uses each track's first observation ID as its canonical ID.
    std::vector<plasfm::EntityId> expectedPointIds;
    for (const auto& [trackId, track] : tracks)
    {
        expectedPointIds.push_back(track.observations.front().id);
    }
    std::sort(pointIds.begin(), pointIds.end());
    std::sort(expectedPointIds.begin(), expectedPointIds.end());
    if (pointIds != expectedPointIds)
    {
        return 1;
    }
    return 0;
}
