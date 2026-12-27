#pragma once

#include <placamera/frame_camera.h>
#include <memory>

namespace plasfm::components::detail
{
// The definition and pose both own a frame ID. Rebuild them together while
// preserving the lens convention and acquisition metadata.
inline placamera::RasterModelPtr reframe(const placamera::FramePinholeModel& camera, const placamera::Pose& pose)
{
    using Frame = placamera::FramePinholeModel;
    using Definition = placamera::FramePinholeDefinition;
    const auto& d = camera.pinholeDefinition();
    const auto& k = d.intrinsics();
    const auto lens = d.principalPointDecomposition()
        ? Definition::create(d.definitionId(), d.calibration(), d.pixelConvention(), pose.frame,
                             d.depthAxisFlipped(), k.pixelPitch, k.uAxisSign, k.vAxisSign,
                             d.projectionModel(), d.sensorMount(), k.projection)
        : Definition::create(d.definitionId(), k, d.distortion(), d.pixelConvention(), pose.frame,
                             d.depthAxisFlipped(), d.projectionModel(), d.sensorMount());
    return std::make_shared<const Frame>(Frame::create(camera.instanceId(), camera.imageId(), lens,
        camera.imageSize(), pose, camera.captureTime(), camera.acquisition()));
}
} // namespace plasfm::components::detail
