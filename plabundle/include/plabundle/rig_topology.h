#pragma once

#include <placamera/frame_numeric_state.h>

#include <array>
#include <cstddef>
#include <vector>

namespace plabundle
{
    /** One rig capture pose shared by the sensors acquired at the same time. */
    struct RigCapture
    {
        int rigId = -1;
        int captureId = -1;
        std::array<double, 9> rigToWorldRotation{{1.0, 0.0, 0.0,
                                                    0.0, 1.0, 0.0,
                                                    0.0, 0.0, 1.0}};
        std::array<double, 3> rigCenterInWorld{{0.0, 0.0, 0.0}};
        bool fixedPose = false;
    };

    /** One sensor-to-rig extrinsic state shared by all captures of a rig. */
    struct RigSensor
    {
        int rigId = -1;
        int sensorId = -1;
        std::array<double, 9> cameraToRigRotation{{1.0, 0.0, 0.0,
                                                     0.0, 1.0, 0.0,
                                                     0.0, 0.0, 1.0}};
        std::array<double, 3> cameraCenterInRig{{0.0, 0.0, 0.0}};
        bool fixedExtrinsic = true;
    };

    /** Binds one raster instance to a capture and a sensor in a rig. */
    struct RigCameraBinding
    {
        int cameraIndex = -1;
        int rigId = -1;
        int captureId = -1;
        int sensorId = -1;
    };

    /** Complete capture/sensor topology consumed by bundle adjustment. */
    struct RigTopology
    {
        std::vector<RigCapture> captures;
        std::vector<RigSensor> sensors;
        std::vector<RigCameraBinding> cameraBindings;

        bool empty() const noexcept
        {
            return captures.empty() && sensors.empty() && cameraBindings.empty();
        }
    };

    /// Validate exactly one binding per camera and at least one fixed sensor per rig.
    placamera::Result<void> validateRigTopology(const RigTopology& topology, std::size_t cameraCount);

    /// Compose camera poses from rig captures and shared sensor extrinsics.
    placamera::Result<std::vector<placamera::FramePinholeNumericState>>
    composeRigCameras(const std::vector<placamera::FramePinholeNumericState>& cameraModels, const RigTopology& topology);

} // namespace plabundle
