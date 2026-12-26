#include "photo_export.hpp"

#include <placamera/frame_camera.h>

#include <cmath>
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
    auto assembled = table(output / "assembled.tsv", "record");
    for (auto id : result.assembledTrackIds)
        assembled << id - 1 << '\n';
    auto cameras = table(output / "cameras.tsv",
        "image\tcx\tcy\tcz\trcw00\trcw01\trcw02\trcw10\trcw11\trcw12\trcw20\trcw21\trcw22"
        "\twidth\theight\tf\tppx\tppy\tk1\tk2\tk3\tp1\tp2");
    std::map<EntityId, placamera::RasterModelPtr> models;
    for (const auto& camera : result.cameras)
    {
        if (!camera.registered || !camera.pose)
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
    double squared = 0;
    std::size_t count = 0;
    auto points = table(output / "points.tsv", "record\tx\ty\tz");
    auto projections = table(output / "projections.tsv", "observation\trecord\timage\tx\ty\terror");
    for (const auto& point : result.points)
    {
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
            squared += error * error;
            ++count;
        }
    }
    for (auto file : {&features, &pairs, &obs, &assembled, &cameras, &points, &projections})
        file->close();
    std::cout << "registered=" << models.size() << "/" << run.input.images.size()
              << " points=" << result.points.size() << " projections=" << count;
    if (count)
        std::cout << " pixel_rms=" << std::setprecision(13) << std::sqrt(squared / count);
    std::cout << '\n';
}
} // namespace plasfm::tools
