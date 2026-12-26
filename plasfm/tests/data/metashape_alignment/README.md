# Six-view comparison with Metashape 2.3.2

This regression uses the six 800 × 600 frames of the supplied
`adaptive_mask_alignment_target` case. Its final alignment is independent
of the earlier `adaptive_assembled_ba_target` snapshot used for the
[30-track replay](../adaptive_assembled_subset/README.md). Both use the same
source image numbers and feature record IDs. The distances below use the
local Metashape coordinate system. There is no surveyed scale or ground truth.

## Inputs and reference

| File | Origin | Purpose |
| --- | --- | --- |
| `images.tsv` | Frame size and `sensors.csv` | Six frames sharing a 700 px focal length, principal point (400, 300) and zero initial distortion. |
| `observations.tsv` | `official_tracks.json` | 597 tracks and 1,343 pixels with scale. No selection flags, poses or point estimates. |
| `assisted_tracks.tsv` | The earlier BA input | Membership for the legacy assisted replay only. |
| `reference_cameras.tsv` | `official_metrics.json` camera transforms | Six camera centers and row-major camera-to-world rotations. |
| `reference_points.tsv` | `official_metrics.json` final point records | 417 points in the final camera frame. |

## Independent reconstruction of all raw tracks

Run these commands from the PlaSFM root after the [CPU build](../../../README.md).
The CMake target copies only `images.tsv` and `observations.tsv` into
`raw-frame-input`. The solver reads those two tables and exports its geometry
and the independently assembled track IDs. A second process fits Sim(3) and
compares the geometry against the camera and point reference tables. The
optional Python report uses a separate NumPy implementation of the fit.

```sh
ctest --test-dir build/cpu -R 'plasfm_raw_' -V
python scripts/compare-metashape.py build/cpu/raw-frame-result.tsv
```

To regenerate a completely separate observation directory, the extractor's
`--raw-only` path needs just `adaptive_mask_alignment_target/official_tracks.json`
and `adaptive_mask_alignment_target/sensors.csv` below the input directory.

```sh
python scripts/prepare-metashape-fixture.py "/path/to/对齐照片/tests/data" --raw-only --output build/raw-input
build/cpu/plasfm_raw_frame_tracks_test build/raw-input build/raw.tsv
build/cpu/plasfm_serialized_fixture_test --compare-raw build/raw.tsv
python scripts/compare-metashape.py build/raw.tsv --output build/raw-report
```

The source image, track and observation indices start at zero. The fixture
adds one for PlaSFM IDs and subtracts one on export. For example, the selected
image IDs 2 and 4 in the library correspond to source frames 1 and 3. Track
identity is preserved even when different records share a pixel. The starting
point is the supplied feature tracks. The separate
[photo regression](../../../docs/photo-reconstruction.md) starts at the input
PNGs and reproduces this track set using masks and adaptive calibration.

| Stage | Source frames or operation | Points | Observations | Shared k1 |
| --- | --- | ---: | ---: | ---: |
| Pair BA | 1 and 3 | 103 | 206 | −0.002627 |
| First resection | Add 5 with 21/24 inliers | 203 | 427 | −0.01924 |
| Second resection | Add 4 with 12/20 inliers | 254 | 540 | −0.040449 |
| Last batch | Add 0 and 2 with 8/8 and 6/9 inliers | 427 | 929 | −0.188809 |
| Local adjustment | Five BA and structure passes | 409 | 877 | −0.203873 |
| Assembly | Re-intersect all measured rays | 442 | 958 | −0.203873 |
| Final adjustment | Five BA and structure passes | 417 | 894 | −0.251252 |

The seed pair is selected from the track graph. Pair 3–5 has the most common
tracks, but the depth information in its three-view trial is weaker. Trials
use temporary calibration states. The winning pair starts the actual growth
from the original sensor. P3P samples use independent rays, alternate a
fixed-inlier fit with reclassification, and require independent support beyond
the minimal sample. Each growth step fixes the first registered pose and
the distance to the last registered frame in image-ID order. BA uses the
feature scales. During growth a nonincreasing weighted cost is required,
with PlaBundle's finite-value, track-validity and constraint checks retained.
Both five-pass refinement stages use the full PlaBundle quality checks.

The raw solver writes `*.assembled.tsv` for auditing. Comparing that export
after the solve against the earlier membership gave the same 442 record IDs
on both platforms. The final passes retain 404, remove 38, and recover 13.
The comparator checks all 417 final IDs, including any missing or extra points.
The report's `membership.csv` lists the disposition of all 597 input records.

| Default 20 iterations, locked CPU stack | Center RMSE | Rotation RMSE | 417-point RMSE | Largest 3D error | Pixel RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Windows MSVC | 4.32e-9 | 9.87e-8° | 2.91e-6 | 1.68e-5 | 0.488213 |
| Linux GCC | 4.12e-9 | 1.22e-7° | 5.77e-6 | 5.24e-5 | 0.488213 |

Only the six centers determine the positive-scale, proper similarity.
The same transform maps the poses and all point coordinates. Rotation errors
use the relative rotation angle and point errors use Euclidean distance by
source ID. All reference point coordinates are exactly representable in
binary32. The observed differences show numerical agreement on this case.
No metric accuracy in physical space can be inferred.

Keep the default iteration budget for this case. At 12 and 16 iterations the
point sets diverged, despite lower pixel RMS. At 20, 30, 40 and 80 iterations
all final record IDs matched on both platforms.

## Assisted regression inputs

Regenerate all tables from the original source tree with Python 3.
The extractor verifies the source SHA-256 manifest and checks every initial
measurement against the ordered track table.

```sh
python scripts/prepare-metashape-fixture.py "/path/to/对齐照片/tests/data"
```

## Assisted reconstruction

1. Begin with the 30-track replay. All six input poses are reset to identity.
   The shared calibration comes from the first assembled input sensor with
   focal length 700 px, principal point (400, 300) and k1 = −0.20387329250578598.
   The 98 pixels, scales, IDs and image assignments must agree with the
   enlarged observation table.
2. Carry the registered PlaSFM cameras and 30 points into the first BA with
   412 additional verified tracks. Use source record numbers to join the
   two sets. The complete table starts at zero, so its image, observation
   and track IDs receive an offset of one inside PlaSFM.
3. Keep the selected anchor pose and baseline length fixed. Alternate joint
   BA and structure refresh five times with up to 40 iterations per solve.
   The previous calibration mask initially contains only k1. PlaBundle
   trials f, cx, cy, k1–k3 and p1–p2 under transition priors. Each pass
   carries the accepted parameters and poses into the next pass. Only k1
   remains active for this case.
4. Recover missing points by intersecting calibrated rays. Reject invalid
   projections, large scale-normalized errors and poorly determined depth.
   The residual threshold uses measurements of already adjusted points.
   A two-view track needs a supporting multiview connection when those
   connections exist. Rejected tracks can return on a later pass.

A caller with already registered cameras and upstream tracks can use the
same public entry point. Indices refer to the input image vector, and
optional point seeds must use the IDs in the active track list.

```cpp
#include <plasfm/plasfm.hpp>

plasfm::bundle::FrameBundleOptions options;
options.anchorCameraIndex = anchorIndex;
options.scaleCameraIndex = scaleIndex;
options.refineScaleCameraPose = true;
options.maxIterations = 40;
options.pointSeeds = seeds;
plabundle::IntrinsicParameterMask previous{};
previous[static_cast<std::size_t>(plabundle::IntrinsicParameter::RadialK1)] = true;
options.adaptiveCalibrationMask = previous;
auto adjusted = plasfm::bundle::refineFrameStructure(
    images, activeTracks, deferredTracks, options, 5);
```

## Alignment and error definitions

Fit a proper, positive-scale similarity on **the six camera centers only**.
Use the same transform for every point and orientation. Centers and points
map as `s Q X + t`. Camera-to-world rotations map as `Q Rcw`. A collinear
trajectory does not determine roll and is rejected. No nearest-neighbor
matching, point-based refit or separate pose correction is applied.

Center and point RMSE are the square root of the mean squared Euclidean
distance per matched record. Rotation RMSE uses the angle of the relative
rotation in degrees. Sparse camera centers are nearly collinear in the
30-track solution, so the report also checks the 15 pairwise relative
rotations, which are invariant under a global rotation.

The 30-track and final sets overlap at 25 records. Records 18, 23, 24, 125
and 262 have no final reference position. The script reports comparisons
against their earlier BA snapshot separately in `intermediate.csv`.
The expanded solve must match every reference ID, including all 25 original
common points, and reproject all 894 retained measurements at positive depth.

| Locked CPU stack, MSVC | Center RMSE | Rotation RMSE | Original 25 RMSE | All 417 RMSE | Pixel RMS |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30 tracks only | 0.565920 | 23.7484° | 73.6122 | — | 0.402883 over 98 |
| Additional tracks and adaptive BA | 8.85e-9 | 2.05e-7° | 3.30e-6 | 4.65e-6 | 0.488213 over 894 |

The expanded solve prioritizes agreement with the full set of scale-weighted
measurements. Its unweighted RMS over the 81 observations of the original
25 common points is 0.7547 px, compared with 0.3469 px in the small solve.
Regression limits allow variation across compilers. The six-center RMSE
must be below 1e-7 and the orientation RMSE below 1e-5 degrees. The 417-point
and 25-point RMSE must both be below 2e-5. The largest 3D distance must be
below 8e-5.

## Replay and independent check

Run from the PlaSFM root after the [CPU build](../../../README.md).
CTest uses C++ only. The optional report script uses Python 3 and NumPy.

```sh
ctest --test-dir build/cpu -R '^plasfm_metashape_alignment_test$' -V
mkdir -p build/comparison
build/cpu/plasfm_serialized_fixture_test --compare-metashape build/comparison
python scripts/compare-metashape.py build/comparison
```

The executable exports `small.tsv` and `refined.tsv` in their own local frames.
Each camera row contains the source image number, center, nine row-major
camera-to-world rotation entries and shared k1. A point row holds the original
record ID and XYZ. An optional `before.tsv` in the same format adds a baseline.
The independent script checks proper rotations and positive depth, fits
Sim(3) by NumPy SVD, and writes `report/summary.csv`, `transforms.json`,
`cameras.csv`, `points.csv`, `measurements.csv` and `intermediate.csv`.
