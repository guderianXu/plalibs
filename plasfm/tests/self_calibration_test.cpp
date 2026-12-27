#include "../src/photos/self_calibration.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <random>

namespace
{
using namespace plasfm;

enum class Motion { General, Translation, Rotation, Planar, NearRotation, NearPlane };

std::vector<TrackInput> scene(double focal, Motion motion, double scale, bool noisy)
{
    std::mt19937 rng(918);
    std::uniform_real_distribution<double> uniform(-1, 1);
    std::vector<TrackInput> tracks;
    for (EntityId i = 0; i < 220; ++i)
    {
        const double x = uniform(rng) * 1.4, y = uniform(rng) * 0.95;
        const double z = motion == Motion::Planar ? 6 : 6 + (motion == Motion::NearPlane ? 1e-5 : 1.8) * uniform(rng);
        TrackInput track{i + 1, {}};
        for (EntityId view = 0; view < 5; ++view)
        {
            const double offset = static_cast<double>(view) - 2;
            const double yaw = motion == Motion::Translation ? 0 : -0.095 * offset;
            const double pitch = motion == Motion::Translation ? 0 : 0.075 * std::sin(1.4 * offset);
            const double length = motion == Motion::Rotation ? 0 : motion == Motion::NearRotation ? 1e-5 : 1.0;
            const double a = x - length * 0.55 * offset;
            const double b = y - length * 0.12 * offset * offset;
            const double depth = std::sin(yaw) * a + std::cos(yaw) * z;
            const double rotatedX = std::cos(yaw) * a - std::sin(yaw) * z;
            const double rotatedY = std::cos(pitch) * b - std::sin(pitch) * depth;
            const double rotatedZ = std::sin(pitch) * b + std::cos(pitch) * depth;
            double u = 640 + focal * rotatedX / rotatedZ;
            double v = 480 + focal * rotatedY / rotatedZ;
            if (noisy)
            {
                u += 0.18 * uniform(rng);
                v += 0.18 * uniform(rng);
                if ((i + 3 * view) % 13 == 0)
                {
                    u = 640 + uniform(rng) * 600;
                    v = 480 + uniform(rng) * 450;
                }
            }
            if (u >= 0 && u < 1280 && v >= 0 && v < 960)
                track.observations.push_back({5 * i + view + 1, view + 1, track.id,
                                              {scale * u, scale * v}, 1, std::nullopt});
        }
        if (track.observations.size() >= 2)
            tracks.push_back(std::move(track));
    }
    return tracks;
}
} // namespace

int main()
{
    using namespace plasfm;
    for (double focal : {863.0, 1543.0})
        for (int scale : {1, 2})
            for (bool noisy : {false, true})
            {
                const auto tracks = scene(focal, Motion::General, scale, noisy);
                const auto fit = photos::estimateFocal(tracks, 1280 * scale, 960 * scale, {});
                assert(fit.source == FocalSource::Geometry);
                assert(fit.testedPairs == 10 && fit.consensusPairs >= 3);
                assert(std::abs(fit.initialFocalPixels / (scale * focal) - 1) < (noisy ? 0.06 : 1e-4));
            }

    for (auto motion : {Motion::Translation, Motion::Rotation, Motion::Planar, Motion::NearPlane, Motion::NearRotation})
    {
        auto tracks = scene(1024, motion, 1, false);
        const auto weak = photos::estimateFocal(tracks, 1280, 960, {});
        assert(weak.source == FocalSource::DiagonalPrior && weak.consensusPairs == 0);
        assert(weak.testedPairs == 10 && weak.degeneratePairs >= 8);
        assert(std::isfinite(weak.initialFocalPixels) && weak.initialFocalPixels > 0);
        const auto noisy = photos::estimateFocal(scene(1024, motion, 1, true), 1280, 960, {});
        assert(noisy.source == FocalSource::DiagonalPrior && noisy.consensusPairs == 0);
        // Duplicating the same three physical points must not create support.
        tracks.resize(3);
        const auto sparse = tracks;
        for (int n = 0; n < 20; ++n)
            tracks.insert(tracks.end(), sparse.begin(), sparse.end());
        assert(photos::estimateFocal(tracks, 1280, 960, {}).source == FocalSource::DiagonalPrior);
    }
    auto pair = scene(1217, Motion::General, 1, false);
    for (auto& track : pair)
        std::erase_if(track.observations, [](const auto& m) { return m.imageId != 1 && m.imageId != 4; });
    const auto single = photos::estimateFocal(pair, 1280, 960, {});
    assert(single.source == FocalSource::Geometry && single.consensusPairs == 1);
    assert(std::abs(single.initialFocalPixels - 1217) < 0.1);
    Callbacks cancel;
    cancel.shouldCancel = [] { return true; };
    assert(photos::estimateFocal(scene(863, Motion::General, 1, false), 1280, 960, cancel).source ==
           FocalSource::Unavailable);
}
