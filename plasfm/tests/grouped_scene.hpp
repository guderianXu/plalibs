#pragma once

#include "plasfm/plasfm.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace test_scene
{
using namespace plasfm;
using Frame = placamera::FramePinholeModel;
constexpr EntityId first = 1001, second = 9000000000ULL;

inline void check(bool ok, const char* what)
{
    if (!ok)
        throw std::runtime_error(what);
}

inline Problem scene(bool unposed, bool perturb)
{
    Problem input;
    const placamera::FrameId world{"test"};
    EntityId next = 1;
    for (int i = 0; i < 90; ++i)
        input.tracks.push_back({EntityId(1 + i), {}});
    for (int j = 0; j < 6; ++j)
    {
        const bool alternate = j % 2 != 0;
        const double focal = alternate ? 830 : 1100;
        const double u0 = alternate ? 925 : 960;
        const auto id = EntityId(10 * j + 5);
        const placamera::ImageId image{std::to_string(id)};
        const auto cx = (j - 2.5) * 0.47, cy = std::sin(1.3 * j) * 0.25;
        const double f = focal + (perturb && !alternate ? 5.0 : 0.0);
        const auto lens = placamera::FramePinholeDefinition::create(
            placamera::CameraDefinitionId{alternate ? "B" : "A"}, {f,f,u0,540},
            placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter, world);
        const auto pose = placamera::Pose::create(world,
            {unposed ? 0.0 : cx, unposed ? 0.0 : cy, 0}, {1,0,0,0,1,0,0,0,1});
        input.images.push_back({id, image, std::make_shared<const Frame>(
            Frame::create(placamera::CameraInstanceId{std::to_string(id)}, image, lens, {1920,1080}, pose)),
            alternate ? second : first});
        for (int i = 0; i < 90; ++i)
        {
            const double z = 6 + 4.0 * (79 * i % 101) / 100.0;
            const double x = ((37 * i % 113 - 56) / 22.0 - cx) / z;
            const double y = ((61 * i % 107 - 53) / 30.0 - cy) / z;
            const double factor = 1 + (perturb && alternate ? -0.012 : 0.0) * (x*x + y*y);
            auto& t = input.tracks[i];
            t.observations.push_back({next++, id, t.id, {u0 + focal * x * factor, 540 + focal * y * factor}, 1, {}});
        }
    }
    return input;
}

inline void asPairs(Problem& input)
{
    EntityId id = 0;
    for (const auto& t : input.tracks)
        for (auto o : t.observations)
        {
            o.trackId = 0;
            input.observations.push_back(o);
        }
    for (std::size_t i = 0; i < input.images.size(); ++i)
        for (std::size_t j = i + 1; j < input.images.size(); ++j)
        {
            VerifiedPair pair{input.images[i].id, input.images[j].id, {}, input.verifiedPairs.size() + 1};
            for (const auto& t : input.tracks)
            {
                const auto find = [&](EntityId image) {
                    return std::find_if(t.observations.begin(), t.observations.end(),
                        [image](const Observation& o) { return o.imageId == image; });
                };
                const auto a = find(pair.firstImageId), b = find(pair.secondImageId);
                if (a != t.observations.end() && b != t.observations.end())
                    pair.inliers.push_back({++id, a->id, b->id});
            }
            if (!pair.inliers.empty())
                input.verifiedPairs.push_back(std::move(pair));
        }
    input.tracks.clear();
}

} // namespace test_scene
