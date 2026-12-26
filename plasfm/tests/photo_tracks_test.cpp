#include "../src/photos/photo_tracks.hpp"

#include <array>
#include <cassert>
#include <fstream>
#include <stdexcept>

namespace
{
using namespace plasfm;
using namespace plasfm::photos;
using plamatch::Match;

std::array<plamatch::HctFeatures, 3> features()
{
    std::array<plamatch::HctFeatures, 3> frames;
    for (std::size_t i = 0; i < frames.size(); ++i)
    {
        auto& frame = frames[i];
        frame.width = 256;
        frame.height = 128;
        const double x = 12.0 + 30 * i;
        frame.keypoints = {{x, 10, 1}, {x, 10, 1}, {x, 33, 3}, {150, 85, 2}};
    }
    return frames;
}

void verifyComponents()
{
    const auto f = features();
    const FeatureViews v{f[0], f[1], f[2]};
    const std::array<Photo, 3> images{};
    TrackBuilder graph(v);
    graph.connect(0, 1, std::array{Match{0, 0}, Match{1, 1}, Match{2, 2}, Match{3, 3}});
    graph.connect(1, 2, std::array{Match{0, 0}, Match{1, 1}, Match{2, 2}});
    // Attach a second observation in view 3 to the component containing row 2.
    graph.connect(0, 2, std::array{Match{2, 3}});
    PhotoResult out;
    graph.finish(images, {}, out);
    assert(out.removedStationary == 1);
    const auto& tracks = out.input.tracks;
    assert(tracks.size() == 3);
    // Same pixels, different orientation IDs. Equal coordinates cannot merge components.
    for (std::size_t i = 0; i < 2; ++i)
    {
        assert(tracks[i].observations.size() == 3);
        assert(tracks[i].id == i + 1);
        const auto& p = tracks[i].observations[0];
        assert(p.pixel.sample == 12.5 && p.pixel.line == 10.5);
        assert(p.id == 1 + i * 3 && p.imageId == 1 && p.trackId == tracks[i].id);
    }
    // A conflict only in view 3 removes both observations there, preserving 1 and 2.
    assert(tracks[2].observations.size() == 2);
    assert(tracks[2].observations[0].imageId == 1 && tracks[2].observations[1].imageId == 2);

    TrackBuilder merge(v);
    merge.connect(0, 1, std::array{Match{0, 0}, Match{1, 1}});
    merge.connect(1, 2, std::array{Match{0, 0}, Match{1, 0}});
    PhotoResult invalid;
    merge.finish(images, {}, invalid);
    assert(invalid.input.tracks.empty());
}

void verifySelection()
{
    const auto f = features();
    const FeatureViews v{f[0], f[1]};
    const std::array<Photo, 2> images{};
    for (std::size_t limit : {0, 2})
    {
        TrackBuilder graph(v);
        graph.connect(0, 1, std::array{Match{0, 0}, Match{1, 1}, Match{2, 2}, Match{3, 3}});
        PhotoOptions settings;
        settings.filterStationary = false;
        settings.tiePointsPerImage = limit;
        PhotoResult out;
        graph.finish(images, settings, out);
        assert(out.removedStationary == 0 && out.input.tracks.size() == (limit ? 2 : 4));
        for (const auto& track : out.input.tracks)
        {
            assert(track.observations.size() == 2);
            if (limit)
                assert(track.observations.front().scale == 1);
        }
    }
}

void writePgm(const std::filesystem::path& path, int width, int height, int masked = -1)
{
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << "P5\n" << width << " " << height << "\n255\n";
    for (int i = 0; i < width * height; ++i)
        file.put(i == masked ? '\0' : '\x7f');
}

void verifyInputs(const std::filesystem::path& dir)
{
    std::filesystem::create_directories(dir);
    const auto a = dir / "blank-a.pgm", b = dir / "blank-b.pgm", small = dir / "small.pgm";
    writePgm(a, 256, 128);
    writePgm(b, 256, 128);
    writePgm(small, 64, 64);
    std::array<Photo, 2> photos{{{a, {}}, {b, {}}}};
    PhotoOptions options;
    options.focalLengthPixels = 200;
    const auto flat = runPhotos(photos, options);
    assert(flat.reconstruction.status == Status::Failed);
    assert(flat.reconstruction.diagnostics.back().code == "photos_no_tracks");
    photos[0].mask = small;
    assert(runPhotos(photos, options).reconstruction.status == Status::InvalidInput);
    photos[0] = {small, {}};
    assert(runPhotos(photos, options).reconstruction.status == Status::InvalidInput);
    photos[0] = {a, {}};
    options.keypointsPerMegapixel = 0;
    assert(runPhotos(photos, options).reconstruction.status == Status::InvalidInput);
    options.keypointsPerMegapixel = 8000;
    options.downscale = 3;
    assert(runPhotos(photos, options).reconstruction.status == Status::InvalidInput);

    // One black pixel in image 2 suppresses its two matching orientation tracks.
    const auto mask = dir / "mask.pgm";
    writePgm(mask, 256, 128, 10 * 256 + 42);
    photos[1].mask = mask;
    const auto f = features();
    const FeatureViews v{f[0], f[1]};
    TrackBuilder graph(v);
    graph.connect(0, 1, std::array{Match{0, 0}, Match{1, 1}, Match{2, 2}});
    PhotoResult out;
    graph.finish(photos, {}, out);
    assert(out.removedByMask == 2 && out.input.tracks.size() == 1);
    assert(out.input.tracks.front().observations.front().pixel.line == 33.5);
}
} // namespace

int main(int argc, char** argv)
{
    assert(argc == 2);
    verifyComponents();
    verifySelection();
    verifyInputs(argv[1]);
}
