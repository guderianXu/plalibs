#pragma once

#include "placamera/frame_camera.h"

#include <array>

namespace placamera::internal
{

    using NormalizedCoordinate = std::array<double, 2>;

    double frameRadialLimit(FrameProjectionModel model, const BrownConradyDistortion& distortion) noexcept;
    namespace frame_detail
    {
        bool usesBrownDistortion(FrameProjectionModel model) noexcept;
        bool cameraPlane(FrameProjectionModel model, const FrameProjectionParameters& shape,
                         const Vector3& camera, NormalizedCoordinate* plane) noexcept;
        RotationMatrix rodrigues(const Vector3& vector) noexcept;
        Vector3 multiply(const RotationMatrix& rotation, const Vector3& vector) noexcept;
        Vector3 transposeMultiply(const RotationMatrix& rotation, const Vector3& vector) noexcept;
        double rollingScan(double line, const ImageSize& imageSize) noexcept;
    }

    bool finiteVector(const Vector3& value) noexcept;
    bool finiteImage(const ImageCoordinate& value) noexcept;
    bool insideImage(const ImageCoordinate& value, const ImageSize& size) noexcept;
    bool validOptions(const EvaluationOptions& options) noexcept;

    struct FixedDirectionPlane
    {
        double q;
        double offsetX;
        double offsetY;
    };
    FixedDirectionPlane fixedDirectionPlane(const FixedDirectionDecentering& fixed, double x, double y) noexcept;

    std::array<NormalizedCoordinate, 2>
    brownJacobian(const BrownConradyDistortion& d, double x, double y) noexcept;
    EvaluationResult<NormalizedCoordinate> invertBrown(const FrameIntrinsics& intrinsics,
                                                        const BrownConradyDistortion& distortion,
                                                        const NormalizedCoordinate& initial,
                                                        const ImageCoordinate& image,
                                                        const EvaluationOptions& options);
    void distort(
        const BrownConradyDistortion& distortion, double x, double y, double* distortedX, double* distortedY) noexcept;

    Vector3 worldToCamera(const Pose& pose, const Vector3& world) noexcept;
    Vector3 cameraToWorld(const Pose& pose, const Vector3& camera) noexcept;
    EvaluationResult<double> signedFrameDepth(const FrameId& groundFrame,
                                              bool depthAxisFlipped,
                                              const Pose& pose,
                                              const GroundCoordinate& ground);
    CameraAcquisitionState normalizedAcquisition(CameraAcquisitionState acquisition, const Vector3& signs);
    RotationMatrix normalizedCameraToWorldRotation(const RotationMatrix& cameraToWorld,
                                                   const std::array<double, 3>& axisSigns) noexcept;

    EvaluationResult<NormalizedCoordinate>
    undistort(const FramePinholeDefinition& definition, const ImageCoordinate& image, const EvaluationOptions& options);

    EvaluationResult<NormalizedCoordinate> undistort(const FrameIntrinsics& intrinsics,
                                                     const BrownConradyDistortion& distortion,
                                                     FrameProjectionModel projectionModel,
                                                     const std::optional<PrincipalPointDecomposition>&
                                                         principalPointDecomposition,
                                                     const ImageCoordinate& image,
                                                     const EvaluationOptions& options,
                                                     double radialLimit = 0.0);

    EvaluationResult<Projection> projectFrame(const FrameId& groundFrame,
                                              const ImageSize& imageSize,
                                              const std::optional<TimeReference>& captureTime,
                                              const FrameIntrinsics& intrinsics,
                                              const BrownConradyDistortion& distortion,
                                              FrameProjectionModel projectionModel,
                                              bool depthAxisFlipped,
                                              const Pose& pose,
                                              const CameraAcquisitionState& acquisition,
                                              const GroundCoordinate& ground,
                                              const EvaluationOptions& options);

    EvaluationResult<Projection> projectFrameSigned(const FrameId& groundFrame,
                                                    const ImageSize& imageSize,
                                                    const std::optional<TimeReference>& captureTime,
                                                    const FrameIntrinsics& intrinsics,
                                                    const BrownConradyDistortion& distortion,
                                                    FrameProjectionModel projectionModel,
                                                    bool depthAxisFlipped,
                                                    const Pose& pose,
                                                    const CameraAcquisitionState& acquisition,
                                                    const GroundCoordinate& ground,
                                                    const EvaluationOptions& options);

    EvaluationResult<Projection> projectFrameAtLine(const FrameId& groundFrame,
                                                    const ImageSize& imageSize,
                                                    const std::optional<TimeReference>& captureTime,
                                                    const FrameIntrinsics& intrinsics,
                                                    const BrownConradyDistortion& distortion,
                                                    FrameProjectionModel projectionModel,
                                                    bool depthAxisFlipped,
                                                    const Pose& pose,
                                                    const CameraAcquisitionState& acquisition,
                                                    const GroundCoordinate& ground,
                                                    double observationLine,
                                                    const EvaluationOptions& options);

    EvaluationResult<ImagingLocus> frameImagingLocus(const FrameId& groundFrame,
                                                     const ImageSize& imageSize,
                                                     const std::optional<TimeReference>& captureTime,
                                                     const FrameIntrinsics& intrinsics,
                                                     const BrownConradyDistortion& distortion,
                                                     const std::optional<PrincipalPointDecomposition>&
                                                         principalPointDecomposition,
                                                     FrameProjectionModel projectionModel,
                                                     bool depthAxisFlipped,
                                                     const Pose& pose,
                                                     const CameraAcquisitionState& acquisition,
                                                     const ImageCoordinate& image,
                                                     double radialLimit,
                                                     const EvaluationOptions& options);

    EvaluationResult<GroundCoordinate> frameGroundAtDepth(const FrameId& groundFrame,
                                                          const ImageSize& imageSize,
                                                          const FrameIntrinsics& intrinsics,
                                                          const BrownConradyDistortion& distortion,
                                                          const std::optional<PrincipalPointDecomposition>&
                                                              principalPointDecomposition,
                                                          FrameProjectionModel projectionModel,
                                                          bool depthAxisFlipped,
                                                          const Pose& pose,
                                                          const CameraAcquisitionState& acquisition,
                                                          const ImageCoordinate& image,
                                                          double positiveDepth,
                                                          double radialLimit,
                                                          const EvaluationOptions& options);

} // namespace placamera::internal
