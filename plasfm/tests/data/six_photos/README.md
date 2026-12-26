# Six-photo regression data

The six PNGs in `images/` and the optional validity rasters in `masks/` are
byte copies from `对齐照片/tests/data/masked_alignment_target` in the supplied
reference workspace. Their SHA-256 values were checked against that directory's
manifest. These are synthetic, parallel-axis images with repeated checkerboard
texture. They have no surveyed scale or ground control.

The default run receives just the six PNGs. They have no EXIF focal metadata.
The initializer tests focal constraints from the observations. These particular
views are weak, so a 50 mm equivalent diagonal prior bootstraps registration.
The initial principal point is centered and distortion starts at zero. The
solver receives no feature, match, track, point, calibration or pose files.
The three controls below specify the sample's 700 px initial focal length.
Only the masked control reads validity rasters. Zero marks an invalid pixel.

| Experiment | Photo inputs | Post-solve reference |
| --- | --- | --- |
| `auto` | Six images | Metashape 2.3.2 build 22956 without a user calibration |
| `bare` | Six images, 700 px | `guided_frame_alignment_target` |
| `masked` | Same six images, six masks and adaptive calibration | `adaptive_mask_alignment_target` |
| `hct` | Six images with ordinary PlaMatch HCT | Same guided reference as `bare`, for comparison only |

Only the independent evaluator reads [the compact endpoints](../photo_reference).
The two supplied controls were packed from Metashape Pro 2.3.2 results, checking the original
`official_metrics.json` and `official_tracks.json` against their respective
SHA-256 manifests first. Each endpoint contains all six final camera transforms,
a digest of the ordered measurement groups, and the final point rows. Each row
stores its original record number, observation signature, zero-based occurrence,
raw multiplicity and three coordinates. Grouping uses image number plus the
complete binary32 x, y and scale measurements. Separate orientations can be
indistinguishable at the pixel level.

To regenerate the two supplied evaluation files from the reference workspace, run the
following from the PlaSFM root. This is optional and is never part of the build,
matching or reconstruction.

```sh
python -B scripts/photo_reference.py "/path/to/对齐照片/tests/data"
```

The third endpoint, `auto.json`, was acquired through the public Metashape
scripting API. Its two SHA-256 entries describe the serialized endpoint and
the ordered observation groups in memory. Repeating the run returned identical
digests. The camera transforms and the adjusted Brown parameters are used only
in post-solve evaluation. To reproduce the capture, run the following with the
Metashape executable from the PlaSFM directory. An empty output folder keeps
the new capture separate from the checked endpoint.

```sh
metashape -r scripts/capture-auto-reference.py tests/data/six_photos/images results/reference
```

See [the photo workflow](../../../docs/photo-reconstruction.md) for initialization,
the CLI, isolation check, comparison and offline report.
