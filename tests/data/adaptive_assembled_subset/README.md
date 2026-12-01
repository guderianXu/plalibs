# Serialized SfM replay fixture

This fixture is a reduced, checked-in slice of the real
`tests/data/adaptive_assembled_ba_target` production boundary:

- six frame cameras and their serialized target poses;
- thirty target sparse points;
- the original serialized observation table for provenance.

`plasfm_serialized_fixture_test` loads the camera and point tables, rebuilds
pixel observations through the public `placamera` model, and feeds those
verified tracks to `plasfm`. The test intentionally records the current
stage-level contract: an initial pair is selected and all thirty point
identities are published. The result reports success when every camera
registers and partial success with an incomplete-registration diagnostic
when a view remains unregistered.
