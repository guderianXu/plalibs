#include "plasfm/plasfm.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>

namespace
{
using namespace plasfm;
namespace fs = std::filesystem;

std::ifstream table(const fs::path& path, const std::string& header)
{
    std::ifstream stream(path);
    std::string line;
    if (!std::getline(stream, line) || line != header)
        throw std::runtime_error("invalid input table " + path.string());
    return stream;
}

Problem readUnposed(const fs::path& directory)
{
    Problem problem;
    auto images = table(directory / "images.tsv", "image\twidth\theight\tf\tcx\tcy\tk1");
    EntityId image;
    int width, height;
    double f, cx, cy, k1;
    const placamera::FrameId frame{"local"};
    const auto origin = placamera::Pose::create(frame, {0, 0, 0}, {1, 0, 0, 0, 1, 0, 0, 0, 1});
    while (images >> image >> width >> height >> f >> cx >> cy >> k1)
    {
        if (k1 != 0)
            throw std::runtime_error("the raw regression must start without radial distortion");
        const auto definition = placamera::FramePinholeDefinition::create(
            placamera::CameraDefinitionId{"sensor"}, placamera::FrameIntrinsics{f, f, cx, cy},
            placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter, frame);
        const auto name = std::to_string(image);
        const placamera::ImageId source{name};
        problem.images.push_back({image + 1, source, std::make_shared<const placamera::FramePinholeModel>(
            placamera::FramePinholeModel::create(placamera::CameraInstanceId{name}, source, definition,
                                                  placamera::ImageSize{width, height}, origin))});
    }
    auto rows = table(directory / "observations.tsv", "observation\trecord\timage\tx\ty\tscale");
    EntityId id, record;
    double x, y, scale;
    std::map<EntityId, TrackInput> tracks;
    std::size_t count = 0;
    while (rows >> id >> record >> image >> x >> y >> scale)
    {
        auto& track = tracks[record];
        track.id = record + 1;
        track.observations.push_back({id + 1, image + 1, track.id, {x, y}, scale, std::nullopt});
        ++count;
    }
    for (auto& entry : tracks)
        problem.tracks.push_back(std::move(entry.second));
    if (!images.eof() || !rows.eof() || problem.images.size() != 6 || count != 1343 || tracks.size() != 597)
        throw std::runtime_error("incomplete raw measurements");
    return problem;
}

void writeResult(const Result& result, const fs::path& path)
{
    std::ofstream out(path);
    out << std::setprecision(17);
    for (const auto& camera : result.cameras)
    {
        if (!camera.registered || !camera.pose)
            throw std::runtime_error("unregistered frame");
        const auto& model = dynamic_cast<const placamera::FramePinholeModel&>(*camera.model);
        const auto& intrinsics = model.pinholeDefinition().intrinsics();
        const auto& d = model.pinholeDefinition().distortion();
        if (intrinsics.focalX != 700 || intrinsics.focalY != 700 ||
            intrinsics.principalX != 400 || intrinsics.principalY != 300 ||
            d.radialK2 != 0 || d.radialK3 != 0 || d.tangentialP1 != 0 || d.tangentialP2 != 0)
            throw std::runtime_error("export expects only the first radial coefficient to change");
        out << "camera\t" << camera.imageId - 1;
        for (double value : camera.pose->center)
            out << '\t' << value;
        for (double value : camera.pose->cameraToWorldRotation)
            out << '\t' << value;
        out << '\t' << model.pinholeDefinition().distortion().radialK1 << '\n';
    }
    for (const auto& point : result.points)
    {
        out << "point\t" << point.id - 1;
        for (double value : point.position.position)
            out << '\t' << value;
        out << '\n';
    }
    if (!out)
        throw std::runtime_error("cannot export reconstruction");
    auto membership = path;
    std::ofstream ids(membership.replace_extension(".assembled.tsv"));
    ids << "record\n";
    for (const auto id : result.assembledTrackIds)
        ids << id - 1 << '\n';
    if (!ids)
        throw std::runtime_error("cannot export reconstructed membership");
}

void checkMeasurements(const Problem& input, const Result& result)
{
    std::map<EntityId, const TrackInput*> tracks;
    for (const auto& track : input.tracks)
        tracks.emplace(track.id, &track);
    std::map<EntityId, placamera::RasterModelPtr> models;
    for (const auto& c : result.cameras)
        models.emplace(c.imageId, c.model);
    std::set<EntityId> ids;
    std::size_t count = 0;
    double squared = 0.0;
    for (const auto& p : result.points)
    {
        const auto& observations = tracks.at(p.id)->observations;
        if (!ids.insert(p.id).second || p.observationIds.size() != observations.size())
            throw std::runtime_error("lost or duplicated track membership");
        std::set<EntityId> members(p.observationIds.begin(), p.observationIds.end());
        for (const auto& obs : observations)
        {
            const auto projected = models.at(obs.imageId)->groundToImage(p.position);
            if (!projected || !members.erase(obs.id))
                throw std::runtime_error("lost or invalid point observation");
            const auto& image = projected.value().image;
            const double error = std::hypot(image.sample - obs.pixel.sample, image.line - obs.pixel.line);
            squared += error * error;
            ++count;
        }
    }
    if (!count || !(std::sqrt(squared / count) < 0.5))
        throw std::runtime_error("invalid reprojections");
    std::cout << "observations=" << count << " pixel_rms=" << std::setprecision(12)
              << std::sqrt(squared / count) << '\n';
}
} // namespace

int main(int argc, char** argv)
try
{
    if (argc != 3)
        throw std::runtime_error("expected input directory and output TSV path");
    const auto input = readUnposed(argv[1]);
    Options options;
    options.initializeFromTracks = true;
    auto result = run(input, options);
    for (const auto& d : result.diagnostics)
        std::cout << d.code << " " << d.message << '\n';
    std::cout << "registered=" << std::count_if(result.cameras.begin(), result.cameras.end(),
                    [](const auto& c) { return c.registered; }) << " points=" << result.points.size() << '\n';
    if (!result.succeeded() || result.cameras.size() != input.images.size() || result.points.empty())
        throw std::runtime_error("failed to reconstruct the raw tracks");
    if (!result.initialImageIds || result.initialPairId || result.assembledTrackIds.empty() ||
        result.tracks.size() != input.tracks.size())
        throw std::runtime_error("missing raw track diagnostics");
    std::cout << "source_seed_images=" << (*result.initialImageIds)[0] - 1 << ','
              << (*result.initialImageIds)[1] - 1 << '\n';
    checkMeasurements(input, result);
    writeResult(result, argv[2]);
    return 0;
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
