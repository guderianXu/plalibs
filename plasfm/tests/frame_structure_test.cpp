#include "plasfm/bundle/frame_bundle.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <string>

namespace
{
using namespace plasfm;

const placamera::FrameId world{"world"};

ImageInput image(EntityId id, double x, double y)
{
    const auto name = std::to_string(id);
    const auto definition = placamera::FramePinholeDefinition::create(
        placamera::CameraDefinitionId{"shared"}, placamera::FrameIntrinsics{600, 600, 400, 300},
        placamera::BrownConradyDistortion{}, placamera::PixelConvention::PixelCenter, world);
    placamera::ImageId imageId{name};
    return {id, imageId, std::make_shared<const placamera::FramePinholeModel>(
        placamera::FramePinholeModel::create(
            placamera::CameraInstanceId{name}, imageId, definition, placamera::ImageSize{800, 600},
            placamera::Pose::create(world, {x, y, 3}, {1, 0, 0, 0, 1, 0, 0, 0, 1})))};
}

TrackInput measure(EntityId id, const std::vector<ImageInput>& images,
                   std::initializer_list<int> views, double depth = 6)
{
    const placamera::GroundCoordinate ground{
        world, {9.5 + 0.3 * (id % 7), 20.0 + 0.2 * (id % 5), 3.0 + depth}};
    TrackInput track{id, {}};
    for (int view : views)
    {
        const auto& camera = images.at(view);
        const auto pixel = camera.camera->groundToImage(ground);
        assert(pixel);
        track.observations.push_back({id * 100 + camera.id, camera.id, id,
                                      pixel.value().image, 1.0, std::nullopt});
    }
    return track;
}

} // namespace

int main()
{
    using namespace plasfm::bundle;
    const std::vector<ImageInput> images{image(11, 10, 20), image(17, 11, 20),
                                         image(25, 10, 21), image(42, 11, 21)};
    FrameBundleOptions options;
    options.refineCameraPose = false;
    std::vector<TrackInput> active;
    for (int i = 0; i < 24; ++i)
        active.push_back(measure(10 + i, images, i % 2 ? std::initializer_list<int>{0, 1, 2}
                                                      : std::initializer_list<int>{1, 2, 3}, 5 + 0.2 * i));

    auto bad = measure(102, images, {0, 1, 2});
    bad.observations[0].pixel.line += 60;
    const std::vector<TrackInput> deferred{
        measure(100, images, {0, 1, 2}), measure(101, images, {2, 0}), bad,
        measure(103, images, {0, 3}), measure(104, images, {0, 1, 2}, 1.0e7)};
    const auto result = refineFrameStructure(images, active, deferred, options, 2);
    if (!result.succeeded() || result.points.size() != active.size() + 2)
        for (const auto& diagnostic : result.diagnostics)
            std::cerr << diagnostic.code << ' ' << diagnostic.message << '\n';
    assert(result.succeeded() && result.points.size() == active.size() + 2);
    assert(result.points[24].id == 100 && result.points[25].id == 101);
    assert(result.points[25].observationIds == std::vector<EntityId>({10125, 10111}));
    assert(std::abs(result.points[25].position.position[2] - 9.0) < 1.0e-9);
    assert(result.cameras.size() == images.size());
    for (std::size_t i = 0; i < images.size(); ++i)
    {
        const auto& given = dynamic_cast<const placamera::FramePinholeModel&>(*images[i].camera);
        assert(result.cameras[i].pose().center == given.pose().center);
    }
    assert(deferred[2].observations[0].pixel.line == bad.observations[0].pixel.line);
    assert(std::count_if(result.diagnostics.begin(), result.diagnostics.end(),
                         [](const auto& d) { return d.code == "frame_structure_refreshed"; }) == 2);

    // No multiview tracks exist in this pair-only graph. Geometry and
    // reprojection still determine the validity of each triangulation.
    std::vector<TrackInput> pairs;
    for (auto track : active)
    {
        track.observations.pop_back();
        pairs.push_back(track);
    }
    const auto pairOnly = refineFrameStructure(images, pairs, {}, options, 2);
    assert(pairOnly.succeeded() && pairOnly.points.size() == pairs.size());

    // A fixed point may not be discarded by one pass and re-triangulated
    // from different rays by another.
    auto fixed = options;
    fixed.fixedTrackIds = {active.front().id};
    fixed.pointSeeds = {{active.front().id, {10, 20, 12}}};
    const auto conflict = refineFrameStructure(images, active, {}, fixed, 2);
    assert(conflict.status == Status::Failed);
    fixed.fixedTrackIds = {deferred[0].id};
    assert(refineFrameStructure(images, active, deferred, fixed, 2).status == Status::InvalidInput);
    auto invalidControl = options;
    invalidControl.pointConstraints.push_back({active.front().id, {10, 20, 8}, 0.0, 1.0});
    assert(refineFrameStructure(images, active, {}, invalidControl).status == Status::InvalidInput);

    assert(refineFrameStructure(images, active, {}, options, 0).status == Status::InvalidInput);
    assert(refineFrameStructure(images, active, {active[0]}, options).status == Status::InvalidInput);
    auto unsupported = options;
    plabundle::IntrinsicParameterMask mask{};
    mask[static_cast<std::size_t>(plabundle::IntrinsicParameter::RadialK4)] = true;
    unsupported.adaptiveCalibrationMask = mask;
    assert(refineFrameStructure(images, active, {}, unsupported).status == Status::InvalidInput);
    mask.fill(false);
    mask[static_cast<std::size_t>(plabundle::IntrinsicParameter::RadialK1)] = true;
    unsupported.adaptiveCalibrationMask = mask;
    auto mixed = images;
    auto state = placamera::FramePinholeNumericState::fromModel(
        dynamic_cast<const placamera::FramePinholeModel&>(*mixed.front().camera));
    state.setIntrinsics({620, 620, 400, 300});
    mixed.front().camera = state.toModel(state.instanceId(), placamera::CameraDefinitionId{"other"}).value();
    assert(refineFrameStructure(mixed, active, {}, unsupported).status == Status::InvalidInput);
    auto invalid = deferred.front();
    invalid.observations[0].scale = std::numeric_limits<double>::quiet_NaN();
    assert(refineFrameStructure(images, active, {invalid}, options).status == Status::InvalidInput);
    invalid = deferred.front();
    invalid.observations[1].imageId = invalid.observations[0].imageId;
    assert(refineFrameStructure(images, active, {invalid}, options).status == Status::InvalidInput);
    invalid.observations.resize(1);
    assert(refineFrameStructure(images, active, {invalid}, options).status == Status::InvalidInput);

    // Test adaptive retriangulation without any of the six-camera records.
    // A sub-pixel inverse that is adequate for noisy data can still miss a
    // deferred track when the active measurements are nearly exact.
    auto calibrated = images;
    for (auto& view : calibrated)
    {
        auto numeric = placamera::FramePinholeNumericState::fromModel(
            dynamic_cast<const placamera::FramePinholeModel&>(*view.camera));
        auto calibration = numeric.calibration();
        calibration.k1 = -0.18;
        calibration.p1 = 0.001;
        calibration.p2 = -0.002;
        calibration.b2 = 0.7;
        numeric.setCalibration(calibration);
        view.camera = numeric.toModel(numeric.instanceId(), placamera::CameraDefinitionId{"brown"}).value();
    }
    FrameBundleOptions adaptive;
    adaptive.refineScaleCameraPose = true;
    adaptive.adaptiveCalibrationMask = mask;
    std::vector<TrackInput> exact;
    for (EntityId i = 10; i < 42; ++i)
    {
        const double depth = 3.5 + 0.1 * (i % 12);
        exact.push_back(measure(i, calibrated, {0, 1, 2, 3}, depth));
        adaptive.pointSeeds.push_back({i, {9.5 + 0.3 * (i % 7), 20.0 + 0.2 * (i % 5), 3.0 + depth}});
    }
    const auto extra = measure(111, calibrated, {0, 1, 2, 3}, 2.8);
    const auto precise = refineFrameStructure(calibrated, exact, {extra}, adaptive, 2);
    if (!precise.succeeded() || precise.points.size() != exact.size() + 1)
        for (const auto& diagnostic : precise.diagnostics)
            std::cerr << diagnostic.code << ' ' << diagnostic.message << '\n';
    assert(precise.succeeded() && precise.points.size() == exact.size() + 1);
    assert(precise.points.back().id == extra.id);
    assert(std::abs(precise.points.back().position.position[2] - 5.8) < 1.0e-8);
    return 0;
}
