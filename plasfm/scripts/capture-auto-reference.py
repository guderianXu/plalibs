"""Run inside Metashape with -r SCRIPT IMAGE_DIRECTORY OUTPUT_DIRECTORY.

Independent evaluator fixture only. No user calibration, masks, camera poses,
matches or saved project are loaded. Never run by the PlaSFM reconstruction.
"""

import hashlib
import json
from pathlib import Path
import sys

import Metashape as ms

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from photo_reference import write_endpoint


def parameters(calibration):
    return {k: float(getattr(calibration, k))
            for k in ("f", "cx", "cy", "k1", "k2", "k3", "k4", "p1", "p2", "b1", "b2")}


def capture(folder, output):
    images = sorted(folder.glob("*.png"))
    if [p.stem for p in images] != [f"camera_{i:02d}" for i in range(6)]:
        raise ValueError("Expected the original six PNGs in camera order")
    doc = ms.Document()
    chunk = doc.addChunk()
    chunk.addPhotos([str(p) for p in images])
    if len(chunk.sensors) != 1 or chunk.sensors[0].user_calib is not None:
        raise ValueError("Expected one uncalibrated sensor")
    sensor = chunk.sensors[0]
    initial = parameters(sensor.calibration)
    old_gpu, old_cpu = ms.app.gpu_mask, ms.app.cpu_enable
    try:
        ms.app.gpu_mask = 0
        ms.app.cpu_enable = True
        chunk.matchPhotos(downscale=1, generic_preselection=False, reference_preselection=False,
                          keypoint_limit=1000, keypoint_limit_per_mpx=8000, tiepoint_limit=4000,
                          guided_matching=True, reset_matches=True, filter_stationary_points=True)
        chunk.alignCameras(reset_alignment=True, adaptive_fitting=False)
    finally:
        ms.app.gpu_mask, ms.app.cpu_enable = old_gpu, old_cpu
    solution = chunk.tie_points
    points = [dict(id=int(p.track_id), coord=list(p.coord)[:3]) for p in solution.points if p.valid]
    cameras, tracks = [], {}
    for i, camera in enumerate(chunk.cameras):
        if camera.transform is None:
            raise ValueError(f"Missing reference camera {i}")
        cameras.append(dict(name=camera.label, aligned=True, transform=[
            [float(camera.transform[j, k]) for k in range(4)] for j in range(4)]))
        for p in solution.projections[camera]:
            tracks.setdefault(int(p.track_id), []).append(
                [i, float(p.coord.x), float(p.coord.y), float(p.size)])
    adjusted = parameters(sensor.calibration)
    if any(adjusted[k] != 0 for k in ("k4", "b1", "b2")):
        raise ValueError("Reference uses an extended camera model")
    metrics = dict(version=ms.app.version, initial=initial, adjusted=adjusted, tracks=len(tracks),
                   points=points, cameras=cameras)
    # Convert sensor offsets and Metashape's two decentering coefficients to
    # absolute principal point and the Brown convention used by PlaCamera.
    brown = dict(f=adjusted["f"], ppx=sensor.width / 2 + adjusted["cx"],
                 ppy=sensor.height / 2 + adjusted["cy"], k1=adjusted["k1"],
                 k2=adjusted["k2"], k3=adjusted["k3"], p1=adjusted["p2"], p2=adjusted["p1"])
    checks = {name: hashlib.sha256(json.dumps(data, allow_nan=False).encode()).hexdigest()
              for name, data in (("metrics.json", metrics), ("measurements.json", tracks))}
    write_endpoint(output, "auto", "six_photos_no_user_calibration", metrics, tracks, checks, brown)
    print(f"Automatic reference: {len(cameras)} cameras, {len(tracks)} tracks, {len(points)} points")


if __name__ == "__main__":
    capture(*map(Path, sys.argv[1:3]))
