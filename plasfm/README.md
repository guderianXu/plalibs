# PlaSFM

PlaSFM reconstructs sparse structure from photos, verified image matches or
prebuilt tracks. The optional photo target uses PlaMatch for CPU or CUDA HCT feature
extraction and matching. The core uses PlaCamera for geometry, PlaCoordinate
for coordinate types, PlaMatrix for numerics and PlaBundle for bundle adjustment.

## Reproduce the CPU stack

Build this revision with the PlaBundle sources from the same PlaLibs
checkout. This supplies `Problem::calibrationGroupMasks` and the positional
gauge checks used by world alignment. The older standalone revision in
[cpu-stack.lock](cpu-stack.lock) predates these APIs. For installed builds,
rebuild and install both libraries together before compiling a consumer.

The following commands run from the `plasfm` directory in PlaLibs. The build
requires CMake 3.25 or newer, a C++20 compiler, OpenMP, Ninja, tinyxml2,
and Google Test. On Ubuntu 24.04, install `libtinyxml2-dev`, `libgtest-dev`,
and `ninja-build`.

```sh
cmake -S . -B build/cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DPLASFM_PLA_ROOT="$PWD/.." \
  -DPLASFM_INSTALL=ON -DPLASFM_BUILD_TESTS=ON \
  -DPLACOORDINATE_BUILD_TESTS=ON -DPLACAMERA_BUILD_TESTS=ON \
  -DPLABUNDLE_BUILD_TESTS=ON \
  -DPLAMATRIX_WITH_CUDA=OFF -DPLAMATRIX_WITH_OPENCL=OFF -DPLAMATRIX_WITH_VULKAN=OFF
cmake --build build/cpu --parallel 2
ctest --test-dir build/cpu --output-on-failure
cmake --install build/cpu --prefix "$PWD/build/install"

cmake -S tests/consumer -B build/consumer -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/build/install"
cmake --build build/consumer
ctest --test-dir build/consumer --output-on-failure
```

Applications link `plasfm::plasfm` after `find_package(plasfm CONFIG REQUIRED)`.
A reconstruction that publishes usable geometry before completion returns
`Status::PartialSuccess`. Check `CameraResult::registered` and diagnostics
alongside the points and components. `Result::succeeded()` indicates a complete
reconstruction.

## Reuse matches and control reconstruction quality

The [external match guide](docs/external-matches.md) covers verified pairs,
unposed tracks, fixed calibration, input poses, constraints and cancellation.
Check `result.quality` for unweighted reprojection statistics and parallax.
`Status::QualityRejected` preserves candidate geometry for inspection.
Each entry in `result.attempts` reports the result, per-stage times and work
counts for one solve. Check `registrationFailures` for the last usable 2D–3D
support, geometric inliers, rejection stage and suggested rematching neighbors.
Use `alignFreeNetwork` with measured point or camera positions to align a
complete free solution before weighted refinement with `PoseMode::RefineInput`.
Rebuild PlaBundle and PlaSFM together when updating the public data structures.

## Start from photos

Enable `PLASFM_WITH_PHOTOS=ON` and set `PLASFM_PLAMATCH_SOURCE_DIR` to the
PlaMatch checkout containing `plamatch/guided_hct.h`, or supply its installed
CMake package. Link `plasfm::photos` and include `<plasfm/photos.hpp>`.
The core-only build keeps its four pinned dependencies.

For Guided HCT on CUDA, build PlaMatch with `PLAMATCH_WITH_PLAMATRIX=ON`
against a CUDA-enabled PlaMatrix that includes `hct_guided.h`. Select
`PhotoOptions::execution = PhotoExecution::PlaMatrixGpu` or pass
`--matcher guided-hct --execution gpu`. CPU remains the default.
The CLI reports the extraction, seed matching and expansion backends.
See [photo execution options](docs/photo-reconstruction.md) for details.

```cpp
std::vector<plasfm::Photo> photos;
for (const auto& path : paths)
    photos.push_back({path, {}});
const auto output = plasfm::runPhotos(photos);
// Check output.reconstruction.status and output.calibration.source.
// The optimized camera models are in output.reconstruction.cameras.
```

Supply `PhotoOptions::candidatePairs` or `--pairs FILE` for a sparse
matching graph. Each edge uses two one-based image IDs in input order.
The [six-photo example](docs/photo-reconstruction.md) runs the CLI, exports
poses, points and measurements, and evaluates them in a separate process.
Use same-size global-shutter perspective frames sharing one sensor. Omit
`--focal-px` for automatic initialization. The photo pipeline estimates
focal length from pair geometry and refines it during registration. When
the evidence is weak, it reports `FocalSource::DiagonalPrior` and uses
the image diagonal with a nominal 50 mm full-frame equivalent to start BA.
Set `requireGeometricFocal` or `--require-geometric-focal` to reject this case.
The default final BA releases focal length, principal point, three radial
and two tangential coefficients. A positive `focalLengthPixels` or
`--focal-px F` selects the existing supplied-focal workflow.

The six PNGs alone produce 1,794 tracks, six poses and 847 points. These
near-parallel views trigger the prior warning. The results reproduce the
uncalibrated Metashape endpoint closely, but focal length and depth remain
ambiguous. The explicit 700 px control retains 877 points. Adding the supplied
masks with adaptive calibration retains 417 points from 597 tracks. Guided
PlaMatch HCT is the default. Select `PhotoMatcher::Hct` or `--matcher hct`
for ordinary HCT.

## Start from unposed tracks

For global-shutter perspective images, put the original
pixel measurements and feature scales in `Problem::tracks`. Give each image,
track, and observation a unique nonzero ID within its type. Set each observation's
`trackId` to its owner's ID and use at most one observation per image in a track.

```cpp
plasfm::Problem problem;
problem.images = images;
problem.tracks = tracks;
plasfm::Options options;
options.initializeFromTracks = true;
const auto result = plasfm::run(problem, options);
```

This mode resets all input poses. It selects an initial pair from common
tracks by calibrated five-point RANSAC and third-view trials, estimates new
poses with P3P and refines shared calibration within each sensor group. Set
`ImageInput::calibrationGroupId` and use `intrinsicGroupMasks` under `Mask`
for separate parameter selections. Check the final lens, mask and geometry
warnings in `result.calibrationGroups`. The returned
`initialImageIds` identify the seed. The `assembledTrackIds` describe the
selection before final BA. Rejected tracks may be recovered. Use `points`
and their observation IDs for the final membership. This mode requires a pair
with at least ten common tracks. Set `recoverComponents` (CLI
`--recover-components`) to build independent local models after a stall.
Merging requires independently triangulated landmarks on both sides and
joint BA. With too few common 3D points, a bidirectional resection must
also pass separate two-view checks before and after BA. `PartialSuccess` can
include all cameras when more than one coordinate system remains. Keep
`componentId` with each camera and point when consuming these models.

The [independent six-view regression](tests/data/metashape_alignment/README.md)
starts from 597 tracks and zero distortion. It reconstructs all six frames
and the same 417 point IDs as Metashape. A separate comparison fits a single
Sim(3) on the six camera centers and applies it to all rotations and points.

## Other inputs

With the default options, prebuilt tracks use the supplied camera poses.
For verified image pairs, initial-pair scoring probes a third view against the
adjusted two-view points. Incremental registration uses calibrated DLT,
deterministic P3P hypotheses and pose refinement. The [six-camera replay](tests/data/adaptive_assembled_subset/README.md)
checks complete registration from a smaller recorded BA input with poses reset.

For already registered perspective frames, `bundle::refineFrameStructure`
alternates BA with multiview triangulation and residual, precision and
connectivity checks. Supply `FrameBundleOptions::adaptiveCalibrationMask`
to test additional shared sensor parameters under transition priors.
The [Metashape
comparison](tests/data/metashape_alignment/README.md) evaluates the small
replay separately from refinement with additional measured tracks. It fits
one Sim(3) on six centers and checks orientations and corresponding points
in the same frame.

See the [capability matrix](docs/capability-matrix.md) for the current scope
and model constraints.
