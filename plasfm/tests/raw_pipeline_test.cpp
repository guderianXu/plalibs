#include "plasfm/plasfm.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>

namespace
{
using namespace plasfm;
using Vec = placamera::Vector3;
const placamera::FrameId world{"synthetic"};
const placamera::RotationMatrix identity{1, 0, 0, 0, 1, 0, 0, 0, 1};
const std::map<EntityId, Vec> centers{
    {7, {-1.1, -0.1, 0.0}}, {13, {0.7, 0.02, -0.1}}, {47, {0.1, -0.7, 0.3}}, {51, {-0.4, 0.8, 0.2}}};

ImageInput image(EntityId id, double focal = 630.0)
{
    // Deliberately invalid as an initialization. All inputs are co-located
    // in an unrelated pose. Only projections below use the true transforms.
    const auto pose = placamera::Pose::create(world, {10, 3, -100}, {0, 1, 0, -1, 0, 0, 0, 0, 1});
    const auto name = std::to_string(id);
    const auto definition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"lens"}, placamera::FrameIntrinsics{focal, focal, 512, 384},
        placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter, world);
    const placamera::ImageId source{name};
    return {id, source, std::make_shared<const placamera::FramePinholeModel>(
        placamera::FramePinholeModel::create(placamera::CameraInstanceId{name}, source,
            definition, placamera::ImageSize{1024, 768}, pose))};
}

Vec point(std::size_t i)
{
    return {static_cast<double>(i * 17 % 43) * 0.08 - 1.6,
            static_cast<double>(i * 23 % 37) * 0.07 - 1.1,
            5.0 + static_cast<double>(i * 13 % 53) * 0.062};
}

Problem observations()
{
    Problem input;
    for (const auto& [id, center] : centers)
        input.images.push_back(image(id));
    for (std::size_t i = 0; i < 132; ++i)
    {
        TrackInput track{1000 + i, {}};
        for (const auto& image : input.images)
        {
            const auto& model = dynamic_cast<const placamera::FramePinholeModel&>(*image.camera);
            const auto view = model.withPose(model.instanceId(),
                placamera::Pose::create(world, centers.at(image.id), identity));
            auto pixel = view.groundToImage({world, point(i)}).value().image;
            if (i >= 120 && image.id == 13)
                pixel.line += 120;
            track.observations.push_back({track.id * 100 + image.id, image.id, track.id, pixel,
                                          1.0 + 0.1 * (i % 3), std::nullopt});
        }
        input.tracks.push_back(std::move(track));
    }
    return input;
}

void check(const Result& result)
{
    if (!result.succeeded() || result.points.size() != 120)
        for (const auto& d : result.diagnostics)
            std::cerr << d.code << ' ' << d.message << '\n';
    assert(result.succeeded());
    assert(result.initialImageIds && !result.initialPairId);
    assert(result.tracks.size() == 132 && result.points.size() == 120);
    assert(result.cameras.size() == 4 && result.components.size() == 1);
    std::vector<components::SimilarityCorrespondence> centersToFit;
    for (const auto& c : result.cameras)
    {
        assert(c.registered && c.pose);
        centersToFit.push_back({c.imageId, c.pose->center, centers.at(c.imageId)});
    }
    const auto fit = components::fitSimilarity(centersToFit);
    assert(fit.succeeded && fit.rms < 1.0e-6);
    for (const auto& c : result.cameras)
    {
        const auto pose = fit.transform.applyPose(*c.pose, world);
        for (std::size_t i = 0; i < 9; ++i)
            assert(std::abs(pose.cameraToWorldRotation[i] - identity[i]) < 1.0e-6);
    }
    for (const auto& p : result.points)
    {
        assert(p.id >= 1000 && p.id < 1120 && p.observationIds.size() == 4);
        const auto actual = fit.transform.apply(p.position.position);
        for (int j = 0; j < 3; ++j)
            assert(std::abs(actual[j] - point(p.id - 1000)[j]) < 1.0e-5);
    }
}
} // namespace

int main()
{
    Options options;
    options.initializeFromTracks = true;
    auto input = observations();
    const auto reference = run(input, options);
    check(reference);
    assert(dynamic_cast<const placamera::FramePinholeModel&>(*input.images[0].camera).pose().center[0] == 10);

    std::reverse(input.images.begin(), input.images.end());
    std::reverse(input.tracks.begin(), input.tracks.end());
    for (auto& track : input.tracks)
        std::reverse(track.observations.begin(), track.observations.end());
    const auto reordered = run(input, options);
    check(reordered);
    assert(reordered.initialImageIds == reference.initialImageIds);
    assert(reordered.assembledTrackIds == reference.assembledTrackIds);
    for (std::size_t i = 0; i < reference.points.size(); ++i)
    {
        assert(reordered.points[i].id == reference.points[i].id);
        assert(reordered.points[i].position.position == reference.points[i].position.position);
    }

    input.images.push_back(image(99));
    const auto partial = run(input, options);
    assert(partial.status == Status::PartialSuccess && partial.points.size() == 120);
    assert(!partial.cameras.back().registered && !partial.cameras.back().pose);
    input.images.back() = image(99, 640.0);
    assert(run(input, options).status == Status::InvalidInput);
    input.images.pop_back();
    auto& obs = input.tracks.front().observations;
    const auto saved = obs.front().imageId;
    obs.front().imageId = obs.back().imageId;
    assert(run(input, options).status == Status::InvalidInput);
    obs.front().imageId = saved;

    bool cancel = false;
    Callbacks callbacks;
    callbacks.onProgress = [&](Stage stage, double) { cancel = stage == Stage::BundleAdjustment; };
    callbacks.shouldCancel = [&] { return cancel; };
    assert(run(input, options, callbacks).status == Status::Cancelled);

    for (auto& track : input.tracks)
        for (auto& m : track.observations)
            m.pixel = {100, 90};
    const auto degenerate = run(input, options);
    assert(degenerate.status == Status::Failed && degenerate.points.empty());
    for (auto& track : input.tracks)
        for (auto& m : track.observations)
            m.pixel = {static_cast<double>(track.id - 800) - m.imageId, 120.0};
    const auto line = run(input, options);
    assert(line.status == Status::Failed && line.points.empty());
    input.tracks.resize(4);
    assert(run(input, options).status == Status::Failed);
}
