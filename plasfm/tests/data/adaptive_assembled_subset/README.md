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

The replay verifies all thirty track identities and their observation
memberships, the selected measured pair, registration status and diagnostics,
and the point IDs and measured views used to compute reprojection RMS. It
requires at least five points with two registered views each and an RMS of at
most one pixel in those views. The baseline published five points from two
registered cameras on GCC and MSVC. The two compilers selected different
valid bootstrap pairs.
