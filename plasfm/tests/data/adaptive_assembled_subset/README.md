# Serialized SfM replay fixture

This reduced slice of the `adaptive_assembled_ba_target` data contains six
frame cameras, thirty reference sparse points, and 98 recorded observations.
Each observation keeps its original pixel coordinates, feature scale, identity,
and image membership. Verified matches are formed only between recorded views
of the same point record. Image IDs are shifted by one for PlaSFM's nonzero
ID convention, and a track is identified by its smallest observation ID.

The camera table stores world-to-camera rotations and world-frame camera
centers. The replay transposes the rotations for PlaCamera. It uses the
reference points only to check the camera import and reprojection convention.
After this check, the test resets **all six poses to identity**. The solve
receives calibration, measured pixels, feature scales and verified matches.
Neither reference positions nor reference camera poses seed the reconstruction.

The replay verifies all thirty track identities and their observation
memberships, the selected measured pair, registration status and diagnostics,
and the point IDs and measured views used to compute reprojection RMS. It
requires a complete reconstruction of six cameras and all 30 points, with
the original 98 measurements. The overall RMS limit is 0.5 px, the per-camera
limit is 1 px, and no individual residual may exceed 2 px. Every point must
have positive depth in all its measured views and at least one triangulation
angle of 1 degree or more. The anchor stays at the origin with a unit baseline.
Reversing the verified pairs and their matches must preserve the winner,
all six camera poses and every point coordinate.

Run the replay from the repository root after building the CPU stack.

```sh
ctest --test-dir build/cpu -R '^plasfm_serialized_fixture_test$' -V
```

With the locked CPU stack, one thread and 12 iterations per BA pass, both
MSVC and GCC selected pair `100008` (source images 1 and 5). Source images
3, 0, 2 and 4 followed with 14, 7, 5 and 7 independent inliers respectively.
The measured RMS was 0.403 px overall and 0.623 px for the worst camera.
The largest residual was 1.336 px. The smallest of the 30 points' widest
triangulation angles was 2.482 degrees. The scale-weighted solve left a
point near infinity. The retry starts from the same poses and points and
weights each track by the reciprocal of its residual degrees of freedom
(`2 * views - 3`) and its exact measurement multiplicity. Repeated records
keep their own IDs. The retry must retain all points and improve both
parallax support and pixel RMS over the scale-weighted solve.

The camera and point tables capture an intermediate BA input. See the
[final Metashape comparison](../metashape_alignment/README.md) for the
separate Sim(3) evaluation and the expanded six-view data.
