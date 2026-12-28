# PlaCamera usage guide

PlaCamera separates reusable camera geometry from application image identity:

- a definition owns immutable calibration;
- a geometry value combines a definition and pose;
- `bindCentralCamera` adds instance ID, image ID, raster size, optional time, and acquisition topology;
- `CameraModelPtr<T>` is the shared, immutable pointer type used by collections
  and import APIs.

The projection-neutral `CentralCamera*` names cover perspective, fisheye,
spherical, and cylindrical sensors. Existing `FramePinhole*` names remain
available for source compatibility.

## Error handling

Recoverable non-numerical operations return `Result<T>` or `Result<void>`.
This includes parsing, file IO, conversion, model binding, collection updates,
registry construction, persistence, and immutable model updates. Numerical
camera operations such as projection, inversion, and intersection return
`EvaluationResult<T>`. Both support the same basic inspection pattern:

```cpp
const auto result = placamera::loadTsaiFramePinhole(
    path, placamera::CameraDefinitionId("camera-0"), placamera::FrameId("world"));
if (!result)
{
    const placamera::CameraError& error = result.error();
    std::cerr << error.source;
    if (error.line)
    {
        std::cerr << ':' << *error.line;
    }
    std::cerr << ": " << error.message << '\n';
    return 1;
}
```

`CameraError` contains a stable `CameraErrorCode`, a message, an optional source
path or source name, and an optional one-based line number. Use `value()` for a
borrowed result value and `takeValue()` when transferring ownership.

Definition and value constructors still throw `CameraValidationError` for
programming errors such as invalid intrinsics or empty identifiers. Expected
runtime failures do not require an exception/output-parameter combination.

## Build a central camera

```cpp
#include <placamera/placamera.h>

#include <iostream>
#include <optional>
#include <utility>

placamera::FrameCalibration calibration;
calibration.f = 1000.0;
calibration.cx = 500.0;
calibration.cy = 400.0;
calibration.b1 = 2.0;
calibration.b2 = -0.25;
calibration.k1 = 0.01;
calibration.p1 = 0.0002;
calibration.principalPointDecomposition =
    placamera::PrincipalPointDecomposition{500.0, 400.0, 0.0, 0.0};

placamera::SensorMountState mount;
mount.fixedTranslation = true;
mount.fixedRotation = true;

const auto definition = placamera::CentralCameraDefinition::create(
    placamera::CameraDefinitionId("calibration"),
    calibration,
    placamera::PixelConvention::PixelCenter,
    placamera::FrameId("body-fixed"),
    false,
    1.0,
    1,
    1,
    placamera::FrameProjectionModel::Perspective,
    mount);

placamera::CentralCameraGeometry geometry{
    definition,
    placamera::Pose::create(
        placamera::FrameId("body-fixed"),
        {0.0, 0.0, 0.0},
        {{1.0, 0.0, 0.0,
          0.0, 1.0, 0.0,
          0.0, 0.0, 1.0}})};

placamera::CameraAcquisitionState acquisition;
acquisition.role = placamera::CameraRole::Keyframe;
acquisition.captureGroupId = placamera::CaptureGroupId("capture-0001");
acquisition.layerIndex = 0;

auto model = placamera::bindCentralCamera(
    std::move(geometry),
    {placamera::CameraInstanceId("image-model"),
     placamera::ImageId("image"),
     placamera::ImageSize{1000, 800},
     std::nullopt,
     acquisition});
if (!model)
{
    std::cerr << model.message() << '\n';
    return 1;
}

const auto projection = model.value()->groundToImage(
    {placamera::FrameId("body-fixed"), {1.0, 2.0, 10.0}});
if (!projection)
{
    std::cerr << projection.message() << '\n';
    return 1;
}
```

The returned `CameraModelPtr<CentralCameraModel>` can be copied cheaply and
stored in an application or PlaBundle-owned collection. Its pointed-to model
cannot be mutated.
Registry construction, state restoration, numeric-state promotion, RPC/ISD
import, and `withOptimizationUpdate` use the same immutable shared ownership;
callers do not need to wrap returned values in another smart pointer.

## Calibration and projection families

`FrameCalibration` is the lossless Metashape-compatible layout:

- sample uses `(f + b1) * x + b2 * y + cx`;
- line uses `f * y + cy`;
- radial distortion uses `k1` through `k4`;
- `p1` and `p2` are the Metashape tangential terms;
- `p3` and `p4` scale the complete tangential field by
  `1 + p3 * r^2 + p4 * r^4`.

The older `FrameIntrinsics` plus `BrownConradyDistortion` constructor keeps the
OpenCV five-coefficient convention. Use `FrameCalibration` for imported
Metashape values so the coefficient convention is explicit.

When a source stores `image_center` and `cx_offset/cy_offset` separately, put
those four values in `principalPointDecomposition` and keep `cx/cy` as the
active absolute principal point. Inverse projection uses the retained split
only when `image_center + offset` still equals the active value. Scaling and
offset optimization update the two terms separately, avoiding a lossy
`cx - offset` reconstruction.

| `FrameProjectionModel` | Mapping | Inverse domain |
|---|---|---|
| `Perspective` | `x/z, y/z` | nonzero focal-plane depth |
| `Fisheye` | equidistant angle, front hemisphere | radius `< pi/2` |
| `EquidistantFisheye` | `rho = theta`, full sphere | radius `< pi` |
| `EquisolidFisheye` | `rho = 2 sin(theta/2)`, full sphere | radius `< 2` |
| `StereographicFisheye` | `rho = 2 tan(theta/2)`, excludes the rear optical axis | finite radius |
| `OrthographicFisheye` | `rho = sin(theta)`, front hemisphere | radius `<= 1` |
| `Unified` | divide by `z + xi * norm(ray)` | invertible branch connected to the forward optical axis |
| `ExtendedUnified` | divide by `alpha * sqrt(beta * (x*x + y*y) + z*z) + (1-alpha) * z` | invertible branch connected to the forward optical axis |
| `DoubleSphere` | apply the Extended Unified denominator with `beta = 1` to the ray shifted by `xi * norm(ray)` along z | invertible branch connected to the forward optical axis |
| `Fov` | `rho = atan(2 tan(omega/2) r/z) / omega`, pinhole limit at zero | `abs(omega) rho < pi/2` |
| `Division` | principal solution of `rho z = r (1 + lambda rho²)` | `lambda rho² <= 1` for positive lambda, otherwise unbounded |
| `Spherical` | longitude/latitude | longitude `[-pi, pi]`, latitude `[-pi/2, pi/2]` |
| `Cylindrical` | longitude and `y/horizontal` | longitude `[-pi, pi]` |

Here `r = hypot(x, y)` and `rho` is the projected radius before Brown distortion.
Perspective, all fisheye families, the sphere-based models, FOV and Division
apply optional Brown distortion after the projection. Spherical and Cylindrical
use their pixel calibration and refine pose only.

Set `FrameIntrinsics::projection` when constructing a shape-based camera:

```cpp
placamera::FrameIntrinsics intrinsics{600.0, 610.0, 640.0, 480.0};
intrinsics.projection = {.xi = -0.15, .alpha = 0.6};
auto definition = placamera::CentralCameraDefinition::create(
    placamera::CameraDefinitionId("wide-camera"), intrinsics, {},
    placamera::PixelConvention::PixelCenter, placamera::FrameId("world"),
    false, placamera::FrameProjectionModel::DoubleSphere);
```

Unified uses `xi >= 0`. Extended Unified uses `alpha` in `[0, 1]` and
`beta > 0`. Double Sphere uses `xi > -1` and `alpha` in `[0, 1]`.
FOV accepts `abs(omega) < pi` in radians. Division accepts any finite `lambda`.
Negative lambda permits some rays with negative optical-axis depth.
Unused fields must retain their defaults. A shape update outside the domain
returns an error and leaves the original model unchanged.

## Static frame kernel

Use `<placamera/frame_kernel.h>` in C++17 or CUDA C++17 translation units.
The functions are inline, double precision and allocation free. A
`placamera::kernel::Frame` holds a lens, optical centre in world coordinates,
two row-major camera transforms and the first pixel centre. It is trivially
copyable. Pass it by value to a CUDA kernel or copy an array of frames to
device memory. The caller controls memory, streams and image bounds.

For field of view and culling, include `<placamera/frame_kernel_bounds.h>`.
Use `imageRect(frame, width, height)` for the full sensor, or pass a
`PixelRect` with continuous edge coordinates in the original grid for a crop.

- `fieldOfView(frame, rect, angles)` measures world-space angles in radians.
  Horizontal and vertical span opposite edge midpoints. `maxHalfAngle` is
  the largest angle to the measured optical axis among perimeter samples
  (128 intervals per edge by default, plus midpoints). Use this estimate for
  planning. A failed or non-forward sample returns an error.
- `normalizedRayBounds(frame.lens, rect, bounds)` encloses the full rectangle
  in camera slopes. `cameraFrustum(frame, rect, frustum)` returns four inward
  unit normals in world coordinates. A point is inside each half-space when
  `dot(normal, point - frustum.eye) >= 0`. Allow for numerical uncertainty
  when testing geometry near a plane.
- Bounds support ideal lenses and observed-to-ideal OpenCV, Metashape and
  fixed-direction fields. Equidistant rays must be bounded strictly inside
  the forward hemisphere. On failure (including a required nonlinear inverse)
  retain all candidates. Never substitute the sampled angles for this bound.
- `intersectsSphere(frustum, center, radius, padding)` tests the four planes
  with an optional outward margin in world units. False proves separation.
  Tangencies, uncertain input and possible corner overlaps return true.
  Supply a frustum from a successful `cameraFrustum` call.

For projection sensitivity, include `<placamera/frame_kernel_projection_bounds.h>`.
The following C++17 functions also run in CUDA device code.

```cpp
using namespace placamera::kernel;
ProjectionScaleBound scale{};
double pixels{};
if (projectionScaleBound(frame, {lower, upper}, padding, scale) == Status::Ok &&
    projectionErrorBound(scale, worldError, pixels) == Status::Ok) {
    // pixels bounds the Euclidean separation of the two image positions.
}
```

- `lower` and `upper` enclose **both** endpoints in world coordinates.
  Padding expands each side of the box. The distance between endpoints
  must be at most `worldError`, in the same units as the camera centre.
  The bound applies to successful projections on the forward branch.
  It does not predict occlusion, visibility, intensity or sampling errors.
- `pixelsPerWorldUnit` bounds the projection derivative throughout that
  box, including non-orthogonal camera axes. `inverseErrorPixels` accounts
  for two inverse solves using the supplied projection options.
- `distortionDerivativeBound(brown, radius, result)` uses a disk on the
  normalized plane. It bounds the displacement and its derivative, excluding
  the identity. A bound for the full stored map is `1 + result.derivative`.
- Scale bounds cover zero-skew ideal pinhole and equidistant lenses, and
  observed-to-ideal seven-coefficient Metashape and fixed-direction fields.
  `supportsProjectionScaleBound(lens)` checks structural eligibility only.
  Unsupported models, nonpositive depths and uncertain inverse branches
  require the caller to keep the original geometry. Do not use an output
  after any non-OK status.

For an installed header-only consumer, use
`find_package(placamera CONFIG REQUIRED COMPONENTS kernel)` and link
`placamera::kernel`. This component can be used without locating the core
dependencies. To load files in a C++17 application, use the host adapter
instead. Building the library itself still requires C++20.

```cmake
find_package(placamera CONFIG REQUIRED COMPONENTS kernel_io)
target_link_libraries(renderer PRIVATE placamera::kernel_io)
set_target_properties(renderer PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)
```

```cpp
#include <placamera/frame_kernel_io.h>

bool firstRay(const std::filesystem::path& path, placamera::kernel::Vec3& ray)
{
    const auto frame = placamera::loadTsaiFrameKernel(path);
    if (!frame)
        return false;
    const double p = frame->firstPixelCenter;
    return placamera::kernel::unproject(*frame, {p, p}, ray) == placamera::kernel::Status::Ok;
}
```

In a C++20 application, include `<placamera/frame_kernel_adapter.h>` and
link `placamera::placamera`. Call `makeFrameKernel` with a
`FramePinholeGeometry`, `FramePinholeModel` or `FramePinholeNumericState`.
The result is a snapshot. Make a new snapshot after calibration or pose
changes. The adapter rejects rolling shutter and projections other than
`Perspective` and `EquidistantFisheye`. It preserves signed raster axes,
skew, flipped pinhole depth and measured axes. It precomputes the fixed
decentering direction and both transforms on the host.

```cpp
#include <placamera/frame_kernel.h>

__global__ void makeRays(placamera::kernel::Frame frame, int width, int height,
                         placamera::kernel::Vec3* rays, unsigned char* valid)
{
    using namespace placamera::kernel;
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height)
        return;
    const int i = y * width + x;
    const double p = frame.firstPixelCenter;
    valid[i] = unproject(frame, {x + p, y + p}, rays[i]) == Status::Ok;
}
```

| Function in `placamera::kernel` | Input | Output |
|---|---|---|
| `unproject` | Frame, pixel | World unit direction from `frame.center` |
| `project` | Frame, world point in the centre's length units | Pixel |
| `opticalAxis` | Frame | World unit direction of the measured camera +Z axis |
| `hasDistortion` | Lens | Whether any effective correction term is active |
| `withoutDistortion` | Lens | Copy with the Brown block reset, preserving the projection and raster |
| `sameLens` | Two lenses, optional comparison mode | Exact equality of all lens fields |
| `worldToCameraPoint` | Frame, world point | Camera coordinates with signed depth in the original length units |
| `cameraToWorldDirection` | Frame, camera bearing | World unit direction, ignoring translation |
| `projectDirection` | Frame, world direction | Pixel, ignoring translation |
| `unprojectCamera` / `projectCamera` | Lens, pixel or camera vector | Unit bearing or pixel in the measured camera axes |
| `undistort` / `distort` | Lens, observed or ideal normalized point | Ideal or observed normalized point |

Use `worldToCameraPoint(frame, point, local)` when you also need depth.
On success, `local.z` retains its sign. Pass `local` to `projectCamera`
to apply the lens domain and raster mapping. To reuse a bearing computed
by `unprojectCamera` across poses, call
`cameraToWorldDirection(frame, bearing, direction)` for each pose. This
uses the stored inverse even when the measured axes are slightly skewed.
A non-finite point transform or bearing returns `Status::InvalidArgument`.
A direction that cannot be normalized returns `Status::OutsideDomain`.
Both functions leave the output unchanged on failure.

Use `opticalAxis(frame, direction)` for the boresight, including cameras
with non-orthogonal measured axes. The output changes only on success.
The ray through the image centre can differ from the boresight.
`withoutDistortion(lens)` preserves the mapping direction and the associated
fisheye domain. `sameLens(a, b)` treats signed zeros as equal and NaNs
as unequal. Pass `LensComparison::SignedZero` for caches that distinguish
positive and negative zero. All fields participate, including inactive terms.

### File calibration and pixel grids

The C++17 host API in `placamera/frame_kernel_io.h` is provided by
`placamera::kernel_io`. Read a file once to obtain both its simulation kernel
and an editable record. The original one-argument loader keeps its permissive
defaults. Strict mode checks lens blocks, required terms and duplicate or
invalid pose and calibration values.

```cpp
placamera::TsaiRecord record;
auto frame = placamera::loadTsaiFrameKernel(path, placamera::TsaiValidation::Strict, &record);
if (!frame) throw std::runtime_error(frame.message());
auto text = placamera::encodeTsai(record);
if (!text) throw std::runtime_error(text.message());
```

Use `decodeTsai` with the same options for in-memory text. For physical
calibrations, the record contains the original measured TSAI matrix, focal
lengths, image centre, pitch and principal offsets in millimetres. The
kernel contains the effective principal point and focal lengths in pixels.
Affine records default to VERSION_4 BrownConradyAffine. Pass
`TsaiAffineFormat::LegacyExtensions` to emit the old seven-term interchange
format. Fixed-direction records retain BrownConrady and phi. Encoding requires
standard image axes. `withoutDistortion(record)` zeros the correction terms
without changing projection, pixel pitch, principal point or pose.

`regridTsai(record, left, top, binning)` crops a physical camera and then bins
square pixel groups while preserving file units and its native origin. The
caller checks image extents and divisibility because TSAI has no image size.
For C++17 or CUDA code use
`kernel::regrid(frame, {left, top, binning, targetFirstPixelCenter})`. It
updates the kernel only on success. Offsets count source pixels from the upper
left edge. A target centre of 0.5 uses edge-origin coordinates and 0 uses
centre-origin coordinates. For an origin change only, pass zero offsets and
a binning factor of one. The world pose and normalized distortion stay fixed.

Coordinates are continuous. `firstPixelCenter` is 0.5 for the seven-term
physical files and 0 for fixed-direction BrownConrady. Add it only when
converting integer indices to coordinates. The functions never add it
automatically. A pinhole accepts positive camera depth. An equidistant
lens with observed-to-ideal correction covers the front hemisphere. Other
equidistant lenses use the full sphere excluding the antipode.

When filling a lens directly, supply normalized coefficients and the
matching `Field` and `Mapping`. `OpenCv` uses p1 for the Y diagonal term,
`Metashape` uses p1 for X, and `FixedDirection` uses p1 and p2 for the
quadratic and quartic amplitudes. The physical-file conversions below are
handled by the host loader. To disable all corrections while retaining
projection, principal point and the calibrated field of view, reset
`frame.lens.brown = {}` and keep `frame.lens.mapping` unchanged.

A call returns `Status::Ok`, `InvalidArgument`, `OutsideDomain` or
`NonConvergence`. Failed calls leave output arguments unchanged. The
optional final `Options` argument bounds the Newton iteration count and
sets the maximum residual in pixels. Defaults are 20 and 1e-10. The
caller must handle failure before using output coordinates.

For device regression tests, configure with `PLACAMERA_BUILD_TESTS=ON`
and `PLACAMERA_BUILD_CUDA_TESTS=ON`, set `CMAKE_CUDA_ARCHITECTURES` to
the target device architecture, build and run `ctest -R FrameKernel`.
CPU-only builds leave the CUDA option off.

### Fitting a physical lens

Link `placamera::kernel_io` and include `<placamera/distortion_fit.h>` in
C++17 host code. Each `DistortionSample` contains the observed and ideal
coordinates of the same ray. Measure both in millimetres from the effective
principal point, with X right and Y up. For pixel indices increasing right
and down use `{(u - u0) * pitch, (v0 - v) * pitch}` with the same origin for
the image and principal point. The caller supplies the ideal projection.
For an equidistant lens the ideal radius is focal length times incidence
angle in radians.

```cpp
#include <placamera/distortion_fit.h>
#include <stdexcept>

placamera::DistortionStatistics checkLens(
    const std::vector<placamera::DistortionSample>& training,
    const std::vector<placamera::DistortionSample>& validation, double pitchMm)
{
    auto fit = placamera::fitBrownConradyAffine(training);
    if (!fit) throw std::runtime_error(fit.message());
    auto errors = placamera::measureBrownConradyAffine(
        validation, fit->coefficients, pitchMm);
    if (!errors) throw std::runtime_error(errors.message());
    return errors.value();
}
```

The fit keeps focal length, principal point and pose fixed. For observed
`(x, y)`, let `q = x*x + y*y` and `s = q*(k1 + q*(k2 + q*k3))`. The ideal
point is

```text
X = x + x*s + p1*(q + 2*x*x) + 2*p2*x*y + ap1*x + ap2*y
Y = y + y*s + 2*p1*x*y + p2*(q + 2*y*y)
```

Use at least four point pairs spanning different radii and azimuths. A
thin SVD solves the least-squares system after scaling each column to unit
length. A rank below seven fails the fit. `scaledConditionNumber` reports
the ratio of the largest to smallest singular values of the scaled system.
Copy the seven physical coefficients to the matching fields of a
`TsaiRecord` with model `TsaiModel::BrownConradyAffine`. The file loader
converts the physical units to the normalized lens for CPU and CUDA.

Score the training and validation sets separately. The report groups
radial distances in pixels by observed-to-ideal correction, numerical
inverse and the uncorrected point separation. Each group contains RMSE,
linearly interpolated P95 and the maximum. A non-finite sample or a
singular or non-converging inverse invalidates the report. Use a separate set to
measure approximation error when converting between lens models.

## Rolling shutter and capture topology

Projection and topology are independent. The definition carries a
`SensorMountState`; each image model carries a `CameraAcquisitionState`:

```cpp
placamera::CameraAcquisitionState acquisition;
acquisition.role = placamera::CameraRole::Keyframe;
acquisition.captureGroupId = placamera::CaptureGroupId("rig-shot-42");
acquisition.masterCameraId = placamera::CameraInstanceId("master-camera-42");
acquisition.layerIndex = 1;
acquisition.rollingShutterMode = placamera::RollingShutterMode::Full;
acquisition.rollingShutter.translation = {0.02, -0.01, 0.005};
acquisition.rollingShutter.rotationVector = {0.0004, -0.0002, 0.0001};
acquisition.rollingShutterInitialized = true;
```

The normalized scan coordinate is `2 * line / image_height - 1`.
Translation and Rodrigues rotation are scaled by that value. `Disabled` adds
no rolling parameters; `Regularized` exposes x/y translation; `Full` exposes
three-axis translation and rotation. `rollingShutterInitialized` records the
initialization lifecycle and does not freeze the parameters.

`groundToImage` solves for the exposure line up to `maximumIterations`.
The reported precision is the maximum absolute sample or line change after
projecting at the returned line. Failure to reach `desiredPrecisionPixels`
returns `NonConvergence`. A present `positiveDepth` is measured in the reference
pose and can be passed directly to `imageToGroundAtDepth`. Normalizing camera
axes transforms the rolling translation and rotation vector into the new basis.
Spherical and cylindrical pair triangulation wraps the horizontal residual
by the longitude period `2 pi focalX`, independent of raster cropping.

`masterCameraId` must differ from the current instance ID. Sensor mount and
acquisition validation fail closed for non-finite transforms or inconsistent
master identities.

## Import a camera project

`importCameraProject` recognizes Middlebury, EPFL/Strecha, COLMAP text,
Metashape XML, and Metashape reference text. Import does not invent application
identities or image sizes missing from the source.

Metashape XML may be UTF-8 (optionally with a BOM) or UTF-16 with a little-endian
or big-endian BOM. The importer converts UTF-16 to UTF-8 and rejects malformed
Unicode with a parse error. Metashape reference text is required to be UTF-8;
UTF-8 BOM is accepted, while GBK, GB18030, and UTF-16 reference text are rejected
explicitly.

```cpp
#include <placamera/formats.h>

const auto imported = placamera::importCameraProject(project_path);
if (!imported)
{
    std::cerr << imported.error().source << ": " << imported.message() << '\n';
    return 1;
}

for (std::size_t index = 0; index < imported->cameras.size(); ++index)
{
    const auto& camera = imported->cameras[index];
    if (!camera.compatibility.isExactlyRepresentable())
    {
        std::cerr << camera.imageName << ": "
                  << camera.compatibility.unsupportedReason.value_or(
                         "unsupported calibration terms")
                  << '\n';
        continue;
    }

    auto geometry = placamera::makeCentralCameraGeometry(
        camera,
        placamera::CameraDefinitionId("definition-" + std::to_string(index)),
        placamera::FrameId("project-world"));
    if (!geometry)
    {
        std::cerr << geometry.message() << '\n';
        return 1;
    }

    placamera::ImageSize image_size{fallback_width, fallback_height};
    if (camera.sourceColmapCamera)
    {
        image_size = {camera.sourceColmapCamera->width, camera.sourceColmapCamera->height};
    }

    auto model = placamera::bindCentralCamera(
        geometry.takeValue(),
        {placamera::CameraInstanceId("instance-" + std::to_string(index)),
         placamera::ImageId(camera.imageName),
         image_size,
         std::nullopt,
         camera.acquisition});
    if (!model)
    {
        std::cerr << model.message() << '\n';
        return 1;
    }
}
```

The import DTO has one source of truth for each concern:

- `camera.calibration` contains the projection family and normalized matrix
  and distortion inspection view;
- `camera.calibration.metashapeCalibration`, when present, is the authoritative
  lossless calibration. Binding verifies that the inspection view agrees with
  it before constructing a model;
- `camera.cameraToWorldRotation` and `camera.center` contain the pose;
- `camera.acquisition` contains rolling-shutter and per-image topology;
- `camera.compatibility` explains source terms that cannot be represented by
  the target central-camera model;
- `sourceColmapCamera` retains the exact COLMAP lens model and raster size;
- `sourceImageId` is the optional source-file ID and is not a PlaCamera
  `ImageId`;
- raw Metashape GNSS/YPR observations remain in `references` until the caller
  chooses coordinate and orientation conventions.

See `examples/project_import.cpp` for a complete executable that binds imported
frames and keeps the resulting models in caller-owned storage.

For COLMAP, `makeCentralCameraGeometry` can bind the equidistant and radial
fisheye variants, `OPENCV_FISHEYE`, `EUCM`, `FOV`, `SIMPLE_DIVISION`, and
`DIVISION` as native cameras, preserving their source projection domains. Use
`ColmapProjector::create(*camera.sourceColmapCamera)` for source-model geometry
such as thin-prism and rational `FULL_OPENCV`. Its
`projectRay` and `unproject` methods use a camera-coordinate ray and PlaCamera
zero-based pixel coordinates.

## Select optimization parameters

The no-argument layout keeps the original 15-value perspective contract for
legacy perspective cameras. Use `FrameOptimizationSelection` when a solver
needs explicit Metashape calibration or rolling-shutter parameters:

```cpp
auto selection = placamera::FrameOptimizationSelection::none();
selection.set(placamera::FrameOptimizationParameter::PoseRotation)
    .set(placamera::FrameOptimizationParameter::PoseTranslation)
    .set(placamera::FrameOptimizationParameter::F)
    .set(placamera::FrameOptimizationParameter::B1)
    .set(placamera::FrameOptimizationParameter::B2)
    .set(placamera::FrameOptimizationParameter::K4)
    .set(placamera::FrameOptimizationParameter::P3)
    .set(placamera::FrameOptimizationParameter::P4)
    .set(placamera::FrameOptimizationParameter::Xi)
    .set(placamera::FrameOptimizationParameter::Alpha)
    .set(placamera::FrameOptimizationParameter::RollingRotation)
    .set(placamera::FrameOptimizationParameter::RollingTranslation);

const auto layout = model.value()->optimizationLayout(selection);
placamera::OptimizationUpdate update{
    placamera::CameraInstanceId("refined-image-model"),
    placamera::CameraDefinitionId("refined-calibration"),
    std::vector<double>(layout.parameterCount(), 0.0)};
const auto refined = model.value()->withOptimizationUpdate(update, selection);
if (!refined)
{
    std::cerr << refined.message() << '\n';
    return 1;
}
```

The layout removes parameters that the selected projection or rolling-shutter
mode cannot use. A nonzero calibration delta requires a new definition ID;
instance-only pose and rolling updates can omit it.

The explicit layout places shape parameters after `P4` and before rolling
motion. Unified selects `Xi`, Extended Unified selects `Alpha` and `Beta`,
Double Sphere selects `Xi` and `Alpha`, FOV selects `Omega`, and Division
selects `Lambda`. Omit a parameter from the selection to keep it fixed.
The default wide-angle layout includes the applicable shape parameters.
Rebuild consumers and use the returned block offsets when migrating solvers
that previously assumed a constant number of wide-angle parameters.

## Analytic frame derivatives

Both `CentralCameraModel` and `CentralCameraNumericState` expose
`groundToImageJacobian(ground, options)`. Check the returned `EvaluationResult`
before accessing its value. Each block has two rows, sample then line.

| Block | Columns |
|---|---|
| `ground` | world X, Y, Z |
| `pose` | left rotation increment in world axes (radians), then camera center X, Y, Z |
| `intrinsics` | f, cx, cy, b1, b2 |
| `distortion` | k1 through k4, then Metashape p1 through p4 |
| `shape` | xi, alpha, beta, omega, lambda |
| `rollingShutter` | Rodrigues vector, then camera-local translation |

The columns follow the explicit selection convention. OpenCV p1 and p2 swap
places when converted to the Metashape convention. Use only the selected
columns when assembling a solver matrix. The legacy 15-parameter perspective
layout uses separate fx and fy and its original tangential order.
`poseJacobian`, `intrinsicsJacobian` and `distortionJacobian` return individual
blocks. For several blocks, evaluate the full Jacobian once.

`imageToBearingJacobian(image, options)` gives the 3 by 2 derivative of the
world unit direction with respect to sample and line. It excludes ray-origin
motion. Both APIs account for rolling rotation, and forward derivatives account
for implicit exposure-line feedback. At singularities such as an orthographic
horizon the inverse derivative can fail even when the ray itself is defined.

For a standalone performance check, configure with
`-DPLACAMERA_BUILD_BENCHMARKS=ON` and build and run `placamera_frame_inverse`
in Release mode. It reports median time over five passes of 150,000 rays for
ideal, purely radial and combined Brown fisheye calibration.

## Optimize a line-scan trajectory

`LineScanModel::optimizationLayout()` keeps the original seven-value global
translation, rotation, and time-bias contract. A solver that needs individual
trajectory knots creates `LineScanNumericState` once and projects directly from
its owned arrays:

```cpp
#include <placamera/linescan_numeric_state.h>

placamera::LineScanOptimizationSelection selection;
selection.knotPositions = true;
selection.knotRotations = true;
selection.timeOffset = true;
selection.positionSecondDifferenceWeight = 4.0;
selection.rotationSecondDifferenceWeight = 9.0;
selection.detector.focalLength = true;
selection.calibration.f = true;
selection.calibration.cx = true;
selection.calibration.cy = true;
selection.calibration.k1 = true;
selection.calibration.k4 = true;
selection.calibration.p1 = true;
selection.calibration.p4 = true;

auto state_result = placamera::LineScanNumericState::fromModel(line_model, selection);
if (!state_result)
{
    std::cerr << state_result.message() << '\n';
    return 1;
}
auto state = state_result.takeValue();

std::vector<double> delta(state.optimizationLayout().parameterCount(), 0.0);
if (const auto applied = state.applyOptimizationDelta(delta); !applied)
{
    std::cerr << applied.message() << '\n';
    return 2;
}

std::vector<double> regularization(state.regularizationResidualCount());
if (const auto written = state.writeRegularizationResiduals(regularization); !written)
{
    std::cerr << written.message() << '\n';
    return 3;
}

const auto refined = state.toModel(
    placamera::CameraInstanceId("refined-line-instance"),
    state.definitionDirty()
        ? std::optional(placamera::CameraDefinitionId("refined-line-definition"))
        : std::nullopt);
```

Each direct `TrajectorySample` carries `TrajectoryKnotConstraints`. Fixed
position or rotation components are absent from the layout. A positive sigma
adds a normalized prior residual for that axis. Smoothness residuals are second
differences multiplied by the square root of the configured weight and include
fixed boundary knots. `LineScanTimeOffsetPrior` supplies the scene-level time
residual. Detector parameters are opt-in through
`LineScanDetectorOptimizationMask`. A `LineScanOptics::completeCalibration`
uses the same `f/cx/cy/b1/b2/k1..k4/p1..p4` equations as frame calibration;
each term is independently selectable through
`LineScanCalibrationOptimizationMask`. If a retained principal decomposition
exists, `cx/cy` deltas change its offsets and recompute the active absolute
principal. Any calibration or detector change requires a new definition ID
when promoting the state.

Frame-composed trajectories remain evaluable as immutable models, but they are
rejected by `LineScanNumericState::fromModel` because they do not expose direct
per-knot pose variables. Successful `projectAtLine`, `groundToImage`, and
`imageToImagingLocus` calls on the numeric state neither rebuild a model nor
resize storage. See `examples/linescan_solver.cpp` for a complete program.

## Persist and restore camera state

The optional `placamera::state` component serializes definitions and instances
separately and restores them through the registry:

```cpp
#include <placamera/state_codec.h>

placamera::ModelRegistry registry;
if (const auto registered = placamera::registerBuiltinJsonModelFactories(registry);
    !registered)
{
    std::cerr << registered.message() << '\n';
    return 1;
}

const auto definition_json =
    placamera::encodeCameraDefinitionJson(model.value()->pinholeDefinition());
const auto instance_json = placamera::encodeCameraInstanceJson(*model.value());
if (!definition_json || !instance_json)
{
    return 2;
}

const auto definition_state =
    placamera::decodeCameraDefinitionJson(definition_json.value());
const auto instance_state =
    placamera::decodeCameraInstanceJson(instance_json.value());
if (!definition_state || !instance_state)
{
    return 3;
}

const auto restored_definition = registry.createDefinition(definition_state.value());
if (!restored_definition)
{
    return 4;
}
const auto restored =
    registry.createInstance(instance_state.value(), restored_definition.value());
if (!restored)
{
    return 5;
}
```

Frame definition schema 4 stores the projection family, sensor mount, and
optional exact principal-point decomposition. The new wide-angle definitions
use schema 5 to also store the projection shape coefficients.
Instance schema 2 stores acquisition topology and rolling motion. The decoder
migrates definition schemas 1 through 3 and instance schema 1 with explicit
defaults. RPC instance schema 2 stores its correction domain and only the
matching payload; schema 1 migrates to normalized-image correction. Line-scan
definition schema 3 stores optional complete calibration, while instance schema
2 stores every direct knot's fixed flags and optional axis sigmas plus the
optional scene time-offset prior. Older line-scan definitions migrate without
complete calibration; instance schema 1 migrates to fixed knots with no prior.
Unknown fields, incompatible model types, and invalid values fail instead of
being ignored.

## Tsai files

Tsai files contain calibration and pose but no PlaCamera image identity:

```cpp
auto geometry = placamera::loadTsaiFramePinhole(
    camera_path,
    placamera::CameraDefinitionId("tsai-definition"),
    placamera::FrameId("world"));
if (!geometry)
{
    std::cerr << geometry.message() << '\n';
    return 1;
}

auto model = placamera::bindCentralCamera(
    geometry.takeValue(),
    {placamera::CameraInstanceId("tsai-instance"),
     placamera::ImageId("image.tif"),
     placamera::ImageSize{width, height}});
```

`saveTsaiFramePinhole` writes geometry back with a `Result<void>` status. See
`examples/tsai_projector.cpp` for loading, binding, and projection.

### Fixed-direction BrownConrady pinhole calibration

Use the same `loadTsaiFramePinhole` and `saveTsaiFramePinhole` functions for
ASP `VERSION_4` / `PINHOLE` files with a `BrownConrady` lens block. The
projection remains `FrameProjectionModel::Perspective`. The Apollo 15 mapping
camera is one application of this lens correction. The file supplies all
parameters, including the decentering direction in radians.

The first pixel centre is (0, 0). With right/down/forward axes, the measured
millimetre coordinates and the corrected ray are given by

```text
u0 = (cu + xp) / pitch
v0 = (cv + yp) / pitch
x = (u - u0) * pitch
y = (v - v0) * pitch
q = x*x + y*y
s = 1 + q*(k1 + q*(k2 + q*k3))
d = q*(p1 + q*p2)
X = x*s - d*sin(phi)
Y = y*s + d*cos(phi)
ray = normalize(R * [X/fu, Y/fv, 1])
```

Projection solves the inverse of this observed-to-ideal correction with
Newton iterations. The loader requires `pitch` and the full lens block
(`xp yp k1 k2 k3 p1 p2 phi`), including zero terms. Use the original file
directly, without fitting its coefficients to another distortion model.

In `FrameCalibration`, set `direction` to `ObservedToIdeal` and
`fixedDirection` to `FixedDirectionDecentering{phi, fu/fv}`. The stored
k1, k2, k3 are scaled by fv², fv⁴, fv⁶ and the two amplitudes p1, p2 by
fv and fv³, using fv in millimetres. The tangential convention is ignored.
The optimizer keeps the angle and calibrated aspect fixed. The k4, p3 and
p4 columns are inactive. Frame JSON schema 7 preserves the lens parameters.
Nonuniform raster resampling preserves rays in memory. The writer rejects a
resampled grid whose two scales cannot be expressed by one pixel pitch.

### Physical TSAI calibration

PlaCamera writes seven-parameter calibrations using its `VERSION_4`
`BrownConradyAffine` extension. The projection line is `PINHOLE` for a
perspective lens or `EQUIDISTANT_FISHEYE` for an equidistant lens. Both
use the front hemisphere. External readers need support for this extension.
The projection and lens block remain explicit even for zero coefficients.

```text
VERSION_4
PINHOLE
fu = 11.952178
fv = 11.952178
cu = 5.632
cv = 5.632
u_direction = 1 0 0
v_direction = 0 1 0
w_direction = 0 0 1
C = 0 0 0
R = 1 0 0 0 1 0 0 0 1
pitch = 0.0055
BrownConradyAffine
xp = 0.030997
yp = -0.004935
k1 = 0.00034
k2 = -8e-06
k3 = 0.0
p1 = -2.1e-05
p2 = -4.3e-05
ap1 = -3e-06
ap2 = -0.000114
```

Supply the raster dimensions when binding. The first pixel centre is
`{0.5, 0.5}`. The common focal length `F = fu = fv`, reference centre
`(cu, cv)`, principal offsets `(xp, yp)` and pixel size `S = pitch` are in
millimetres. The effective focal length is F/S pixels. The physical plane
is right/up, so the principal point is `((cu + xp)/S, (cv - yp)/S)` in
right/down raster coordinates. Observed pixel `(u,v)` maps to the corrected
millimetre plane as follows.

```text
x = u*S - cu - xp
y = cv - v*S - yp
q = x*x + y*y
s = 1 + q*(k1 + q*(k2 + q*k3))
X = x*s + p1*(q + 2*x*x) + 2*p2*x*y + ap1*x + ap2*y
Y = y*s + p2*(q + 2*y*y) + 2*p1*x*y
```

In the Y-down normalized plane the three radial terms scale by F², F⁴ and F⁶.
Metashape tangential coefficients become (F p1, −F p2).
`affineX = ap1` and `affineY = -ap2` add a linear term to the first Brown
output using the original polynomial input. The usual `b1` and `b2` act later
in the pixel transform.

`DistortionDirection::ObservedToIdeal` applies the polynomial when constructing
a ray. Projection solves the inverse with Newton iterations and reports
`NonConvergence` when the requested precision cannot be reached. The default
`IdealToObserved` keeps the original projection direction. Directed calibration
and input affine terms are currently supported for perspective and equidistant
frame cameras. The existing optimization columns keep their original meanings.
The two input affine coefficients and measured axis correction are fixed.

For a measured rotation R, the reader keeps a proper pose Q and a lower
triangular factor L such that Rᵀ = L Qᵀ. This preserves the measured axes
even when the input matrix is slightly non-orthogonal.
The writer reconstructs the measured axes on export. Frame JSON schema 6
preserves direction, input affine terms and the axis factor. Standard definitions
keep their previous schemas. Rebuild binary consumers after the public
calibration layout changes.

#### Legacy seven-parameter files

`loadTsaiFramePinhole` and `readTsaiFramePinhole` also accept the older
`TSAI` block with `sat_sim_distortion_model` set to 1 (pinhole) or 2
(equidistant fisheye). The physical focal length and pixel size come from
`sat_sim_focal_length_mm` and `sat_sim_pixel_size_mm`, even when the nominal
pixel focal length differs. The reference centre stays at `(cu/pitch, cv/pitch)`
pixels. The offsets `sat_sim_principal_x_mm` and `sat_sim_principal_y_mm`
become `xp` and `yp`. The two `sat_sim_ap1` and `sat_sim_ap2` coefficients
become `ap1` and `ap2`. Incomplete or mixed lens blocks fail at import.

Loading an old file and saving it normally converts it to `BrownConradyAffine`.
To supply an older reader, select `TsaiAffineFormat::LegacyExtensions` on
either the stream or path writer. This writes `pitch = 1` and effective
pixel focal lengths. The choice only affects seven-parameter lenses.

```cpp
auto geometry = placamera::loadTsaiFramePinhole(path, definitionId, worldFrame);
if (geometry)
{
    auto current = placamera::saveTsaiFramePinhole(geometry.value(), "current.tsai");
    auto legacy = placamera::saveTsaiFramePinhole(
        geometry.value(), "legacy.tsai", placamera::TsaiAffineFormat::LegacyExtensions);
}
```

The `test/fixtures/tsai/` directory contains two pinhole calibrations
(`physical_pinhole_01.tsai` and `physical_pinhole_02.tsai`) and two equidistant
fisheye calibrations (`physical_equidistant_fisheye_01.tsai` and
`physical_equidistant_fisheye_02.tsai`). Each uses a zero camera centre and
a measured mounting matrix. Run `ctest -R 'PhysicalTsai|RetainsObservedToIdeal'`
from the build directory for reference rays, projection, file and state round
trips, Jacobians, failure paths and the fisheye boundary.

## RPC correction domains

The normalized-image affine uses normalized uncorrected sample and line as its
independent variables. The physical ground affine uses longitude and latitude
differences from the RPC normalization centre in degrees and height difference
in metres. Select the domain explicitly:

```cpp
placamera::RpcGroundCorrection ground;
ground.sampleOffsetPixels = 0.25;
ground.lineOffsetPixels = -0.5;
ground.sampleLongitudePixelsPerDegree = 0.01;
ground.lineLatitudePixelsPerDegree = -0.02;

const auto model = placamera::RpcModel::createWithCorrection(
    placamera::CameraInstanceId("rpc-instance"),
    placamera::ImageId("rpc-image"),
    definition,
    placamera::ImageSize{2048, 2048},
    placamera::RpcCorrection::groundCoordinates(ground));

if (model.correctionDomain() != placamera::RpcCorrectionDomain::GroundCoordinates ||
    !model.groundCorrection())
{
    return 1;
}
```

`normalizedImageCorrection()` and `groundCorrection()` return null for the
other domain. The legacy `imageCorrection()` accessor throws on a ground-domain
model so a caller cannot silently reinterpret the eight physical coefficients
as the six normalized-image coefficients. Optimization layout and state JSON
also follow the selected domain. See `examples/rpc_correction.cpp` for a
complete executable.

RPC models also expose `groundToImageJacobian()`, an analytic 2x3 Jacobian
whose columns are longitude in degrees, latitude in degrees, and ellipsoidal
height in metres. Fixed-height RPC inversion uses this Jacobian directly. RPC
stereo intersection uses the same analytic projection derivatives by default;
set `RpcIntersectionOptions::useAnalyticJacobian` to `false` to retain the
finite-difference path for comparisons or diagnostics.

## RPC raster import

The optional `placamera::gdal` component reads RPC00B metadata and raster size
and returns an identified immutable model:

```cpp
const auto model = placamera::importRpcRasterModel(
    raster_path,
    placamera::CameraDefinitionId("rpc-definition"),
    placamera::CameraInstanceId("rpc-instance"),
    placamera::ImageId("rpc-image"),
    placamera::FrameId("EPSG:4978"));
if (!model)
{
    std::cerr << model.error().source << ": " << model.message() << '\n';
    return 1;
}
```

Link `placamera::gdal`. See `examples/rpc_raster_import.cpp` for the complete
command-line program.

## Planetary line-scan ISD import

The optional `placamera::state` component imports a USGSCSM planetary
line-scanner ISD as an immutable model plus source metadata:

```cpp
const auto imported = placamera::importPlanetaryLineScanIsd(
    isd_path,
    placamera::CameraDefinitionId("isd-definition"),
    placamera::CameraInstanceId("isd-instance"),
    placamera::ImageId("isd-image"));
if (!imported)
{
    std::cerr << imported.error().source << ": " << imported.message() << '\n';
    return 1;
}

const placamera::CameraModelPtr<placamera::LineScanModel>& model = imported->instance;
```

An ISD may add `complete_calibration` (the alias
`metashape_calibration` is also accepted) with `f`, optional remaining
Metashape coefficients, `sample_pitch_mm`, and the three-part exact principal
description `image_center`, `cx_offset`, and `cy_offset`. All three principal
fields must appear together. With detector geometry, calibrated offsets from
`cx/cy` are converted through the sample pitch before the detector affine.
`LineScanPixelConvention::PixelCenter` applies the explicit half-pixel shift at
the public boundary; stored complete-calibration coordinates remain zero based.

Link `placamera::state`. See `examples/isd_import.cpp` for the complete
command-line program.

## Build the examples

```bash
cmake -S . -B build/examples \
  -DPLACAMERA_BUILD_EXAMPLES=ON \
  -DPLACAMERA_BUILD_STATE=ON \
  -DPLACAMERA_BUILD_REFERENCE=ON \
  -DPLACAMERA_BUILD_GDAL=ON \
  -DCMAKE_PREFIX_PATH=/path/to/dependencies
cmake --build build/examples
```
