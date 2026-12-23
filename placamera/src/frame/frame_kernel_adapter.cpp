#include "placamera/frame_kernel_adapter.h"

#include "internal/kernel_brown.h"

namespace placamera
{
    namespace
    {
        using Packed = Result<kernel::Frame>;

        template <class Camera>
        Packed pack(const Camera& camera, const Pose& pose, RollingShutterMode shutter)
        {
            if (shutter != RollingShutterMode::Disabled)
                return Packed::failure(CameraErrorCode::UnsupportedModel, "frame kernel requires a static pose");
            const auto projection = camera.projectionModel();
            if (projection != FrameProjectionModel::Perspective && projection != FrameProjectionModel::EquidistantFisheye)
                return Packed::failure(CameraErrorCode::UnsupportedModel, "unsupported frame kernel projection");

            const auto& k = camera.intrinsics();
            const auto& d = camera.distortion();
            kernel::Frame result;
            auto& lens = result.lens;
            lens.fx = k.focalX;
            lens.fy = k.focalY;
            lens.cx = k.principalX;
            lens.cy = k.principalY;
            lens.skew = k.skew;
            lens.signX = k.uAxisSign;
            lens.signY = k.vAxisSign;
            lens.projection = projection == FrameProjectionModel::Perspective ? kernel::Projection::Pinhole
                                                                             : kernel::Projection::Equidistant;
            lens.mapping = d.direction == DistortionDirection::ObservedToIdeal ? kernel::Mapping::ObservedToIdeal
                                                                               : kernel::Mapping::IdealToObserved;
            lens.brown = internal::kernelBrown(d);
            result.center = {pose.center[0], pose.center[1], pose.center[2]};
            result.firstPixelCenter = camera.pixelConvention() == PixelConvention::PixelCorner ? 0.5 : 0.0;

            // World to measured camera is L Q^T. Back-projection needs Q L^-1,
            // not the transpose. A flipped pinhole uses the same x/z and y/z.
            const auto& q = pose.cameraToWorldRotation;
            const double sign = camera.depthAxisFlipped() ? -1.0 : 1.0;
            for (int j = 0; j < 3; ++j)
            {
                const auto column = k.axes.apply({q[3*j], q[3*j+1], q[3*j+2]});
                Vector3 basis{};
                basis[j] = 1;
                const auto inverse = k.axes.solve(basis);
                for (int i = 0; i < 3; ++i)
                {
                    const int index = 3*i + j;
                    result.worldToCamera[index] = sign*column[i];
                    result.cameraToWorld[index] = sign*(q[3*i]*inverse[0] + q[3*i+1]*inverse[1] + q[3*i+2]*inverse[2]);
                    if (!std::isfinite(result.worldToCamera[index]) || !std::isfinite(result.cameraToWorld[index]))
                        return Packed::failure(CameraErrorCode::InvalidPose, "non-finite measured camera axes");
                }
            }
            return Packed::success(result);
        }
    }

    Result<kernel::Frame> makeFrameKernel(const FramePinholeGeometry& geometry)
    {
        if (!geometry.definition)
            return Packed::failure(CameraErrorCode::InvalidArgument, "missing frame definition");
        const auto& pose = geometry.pose;
        if (geometry.definition->groundFrame() != pose.frame)
            return Packed::failure(CameraErrorCode::FrameMismatch, "frame definition and pose use different frames");
        try
        {
            Pose::create(pose.frame, pose.center, pose.cameraToWorldRotation);
        }
        catch (const CameraValidationError& error)
        {
            return Packed::failure(error.code(), error.what());
        }
        return pack(*geometry.definition, pose, RollingShutterMode::Disabled);
    }

    Result<kernel::Frame> makeFrameKernel(const FramePinholeModel& model)
    {
        return pack(model.pinholeDefinition(), model.pose(), model.acquisition().rollingShutterMode);
    }

    Result<kernel::Frame> makeFrameKernel(const FramePinholeNumericState& state)
    {
        return pack(state, state.pose(), state.acquisition().rollingShutterMode);
    }
}
