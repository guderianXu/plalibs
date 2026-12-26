"""Evaluate a completed plasfm_photos export. The solver never calls this script."""

import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path

import numpy as np

from photo_reference import HERE, SOURCES, digest, identify
from sim3_metrics import angle, fit, matrix, rms, rows, save, unique, unpack, vector


FIELDS = ("f", "ppx", "ppy", "k1", "k2", "k3", "p1", "p2")


def read_solution(folder):
    cameras, points, calibration = {}, {}, {}
    for row in rows(folder / "cameras.tsv"):
        image = int(row["image"])
        center = [float(row["c" + a]) for a in "xyz"]
        rotation = [[float(row[f"rcw{i}{j}"]) for j in range(3)] for i in range(3)]
        unique(cameras, image, (center, rotation))
        calibration[image] = tuple(float(row[k]) for k in FIELDS)
    for row in rows(folder / "points.tsv"):
        unique(points, int(row["record"]), np.array([float(row[k]) for k in "xyz"]))
    if len(set(calibration.values())) != 1:
        raise ValueError("Expected one common calibration")
    return (*unpack(cameras, points), calibration[0])


def read_measurements(folder):
    tracks = defaultdict(list)
    observed = {}
    for row in rows(folder / "observations.tsv"):
        record, image = int(row["record"]), int(row["image"])
        measurement = (image, *(float(row[k]) for k in ("x", "y", "scale")))
        if any(float(np.float32(x)) != x for x in measurement[1:]):
            raise ValueError("Expected HCT observations with exact binary32 precision")
        tracks[record].append(measurement)
        unique(observed, int(row["observation"]), (record, *measurement))
    if sorted(tracks) != list(range(len(tracks))):
        raise ValueError("Non-contiguous track IDs")
    return identify(tracks), observed


def save_cloud(path, points):
    """Write every aligned vertex, including points lacking a reference counterpart."""
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write("ply\nformat ascii 1.0\ncomment PlaSFM in reference local units\n")
        stream.write(f"element vertex {len(points)}\n")
        stream.write("property double x\nproperty double y\nproperty double z\nproperty uint track\nend_header\n")
        for row in points:
            coords = " ".join(format(row["aligned_" + a], ".17g") for a in "xyz")
            stream.write(f'{coords} {row["record"]}\n')


def project(local, intrinsics):
    f, cx, cy, k1, k2, k3, p1, p2 = intrinsics
    x, y, depth = local
    if not depth > 0:
        raise ValueError("Non-positive depth")
    x, y = x / depth, y / depth
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    px = cx + f * (x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x))
    py = cy + f * (y * radial + 2 * p2 * x * y + p1 * (r2 + 2 * y * y))
    return px, py


def reprojections(folder, solution, measurements):
    centers, rotations, points, intrinsics = solution
    output = {}
    for row in rows(folder / "projections.tsv"):
        obs = int(row["observation"])
        record, image, u, v, scale = measurements[obs]
        if (record, image) != (int(row["record"]), int(row["image"])):
            raise ValueError("Projection does not belong to this image and point")
        px, py = project(rotations[image].T @ (points[record] - centers[image]), intrinsics)
        error = np.hypot(px - u, py - v)
        if not np.allclose([px, py, error], [float(row[k]) for k in ("x", "y", "error")], rtol=0, atol=1e-8):
            raise ValueError(f"Independent Brown projection failed at observation {obs}")
        unique(output, obs, dict(observation=obs, record=record, image=image, x=u, y=v, scale=scale,
                                 projected_x=px, projected_y=py, error_px=error))
    if output.keys() != {i for i, m in measurements.items() if m[0] in points}:
        raise ValueError("Missing observations of reconstructed points")
    return list(output.values())


def evaluate(folder, reference, output):
    solution = read_solution(folder)
    c, r, points, intrinsics = solution
    keys, measurements = read_measurements(folder)
    if not points.keys() <= keys.keys():
        raise ValueError("Reconstructed points must refer to input tracks")
    pixels = reprojections(folder, solution, measurements)
    ref = json.loads(reference.read_text(encoding="utf-8"))
    transforms = np.array(ref["cameras"])
    target_poses = {i: (m[:3, 3], m[:3, :3]) for i, m in enumerate(transforms)}
    target_points, records, ref_counts = {}, {}, {}
    for record, fingerprint, ordinal, multiplicity, x, y, z in ref["points"]:
        if not (0 <= ordinal < multiplicity and ref_counts.setdefault(fingerprint, multiplicity) == multiplicity):
            raise ValueError("Invalid reference observation multiplicity")
        unique(target_points, (fingerprint, ordinal), np.array([x, y, z]))
        unique(records, record, (fingerprint, ordinal))
    ct, rt, target = unpack(target_poses, target_points)
    scale, q, t = fit(c, ct)
    aligned_c = scale * c @ q.T + t
    aligned_r = q @ r
    distances, angles = np.linalg.norm(aligned_c - ct, axis=1), angle(aligned_r, rt)
    spread = np.linalg.svd(ct - ct.mean(0), compute_uv=False)
    span = np.linalg.norm(ct[:, None] - ct, axis=-1).max()
    relative = [angle(r[i].T @ r[j], rt[i].T @ rt[j]) for i, j in itertools.combinations(range(6), 2)]
    cameras, held_out = [], []
    for i in range(6):
        # Separate diagnostic only. The all-center transform above is the
        # single transform applied to the published poses and sparse cloud.
        keep = np.arange(len(c)) != i
        s5, q5, t5 = fit(c[keep], ct[keep])
        held_out.append(np.linalg.norm(s5 * (q5 @ c[i]) + t5 - ct[i]))
        errors = [p["error_px"] for p in pixels if p["image"] == i]
        if not errors:
            raise ValueError("Registered camera lacks point observations")
        cameras.append(dict(image=i, center_error=distances[i], rotation_deg=angles[i], views=len(errors),
                            rms_px=rms(errors), held_out_center_error=held_out[-1],
                            **vector("aligned_c", aligned_c[i]),
                            **vector("reference_c", ct[i]), **matrix("aligned_rcw", aligned_r[i]),
                            **matrix("reference_rcw", rt[i])))

    # No nearest-neighbour assignment or 3D fitting. Check complete measurements
    # and use an occurrence index for indistinguishable orientation variants.
    lookup = {key: record for record, key in records.items()}
    counts = Counter(key[0] for key in keys.values())
    pairs, errors, single = [], [], []
    for record, xyz in sorted(points.items()):
        key = keys[record]
        position = scale * (q @ xyz) + t
        error = None
        if key in target:
            error = np.linalg.norm(position - target[key])
            errors.append(error)
            if counts[key[0]] == ref_counts[key[0]] == 1:
                single.append(error)
        pairs.append(dict(record=record, reference_record=lookup.get(key, ""), multiplicity=counts[key[0]],
                          reference_multiplicity=ref_counts.get(key[0], ""), occurrence=key[1],
                          error_3d=error, **vector("aligned_", position),
                          **vector("reference_", target.get(key, [""] * 3))))
    if not errors or not single:
        raise ValueError("No unambiguous common 3D points")
    assembled = [int(x["record"]) for x in rows(folder / "assembled.tsv")]
    if len(assembled) != len(set(assembled)) or not set(assembled) <= keys.keys():
        raise ValueError("Invalid assembled membership")
    feature_rows, match_rows = rows(folder / "features.tsv"), rows(folder / "pairs.tsv")
    if (sorted(int(x["image"]) for x in feature_rows) != list(range(6)) or
            sorted((int(x["first"]), int(x["second"])) for x in match_rows) != list(itertools.combinations(range(6), 2))):
        raise ValueError("Missing feature or image pair statistics")
    summary = dict(
        registered=len(cameras), seeds=sum(int(x["seeds"]) for x in feature_rows),
        detail=sum(int(x["detail"]) for x in feature_rows), image_pairs=len(match_rows),
        candidates=sum(int(x["candidates"]) for x in match_rows),
        retained_matches=sum(int(x["retained"]) for x in match_rows),
        tracks=len(keys), measurements=len(measurements), distinct_measurement_sets=len(counts),
        ordered_measurements_equal=(len(keys) == ref["track_count"] and len(measurements) == ref["observation_count"]
                                    and digest(keys) == ref["ordered_track_digest"]),
        assembled=len(assembled), points=len(points), reference_points=len(target), matched=len(errors),
        missing=len(target) - len(errors), extra=len(points) - len(errors),
        projections=len(pixels), rms_px=rms([p["error_px"] for p in pixels]),
        center_rmse=rms(distances), center_max=max(distances), rotation_rmse_deg=rms(angles),
        held_out_center_rmse=rms(held_out), reference_span=span, reference_spread_ratio=spread[1] / spread[0],
        rotation_max_deg=max(angles), relative_rotation_rmse_deg=rms(relative),
        point_rmse=rms(errors), point_median=np.median(errors), point_p95=np.percentile(errors, 95),
        point_max=max(errors), unambiguous_points=len(single), unambiguous_rmse=rms(single),
        focal_px=intrinsics[0], reference_source=ref["source"])
    output.mkdir(parents=True, exist_ok=True)
    if (folder / "calibration.tsv").is_file():
        init, = rows(folder / "calibration.tsv")
        summary.update(focal_source=init["source"], initial_focal_px=float(init["initial_f_px"]),
                       **{k: int(init[k]) for k in ("tested_pairs", "degenerate_pairs",
                                                   "informative_pairs", "consensus_pairs")})
    if "brown" in ref:
        expected = tuple(ref["brown"][k] for k in FIELDS)
        values = [dict(parameter=k, estimated=v, reference=w, difference=v - w)
                  for k, v, w in zip(FIELDS, intrinsics, expected)]
        save(output / "calibration.csv", values)
        # Use the same physical measurements for both residuals, never the
        # 3D alignment. Reference-only 3D points cannot contribute here.
        ours, theirs = [], []
        for p in pixels:
            key = keys[p["record"]]
            p["reference_error_px"] = None
            if key in target:
                i = p["image"]
                u, v = project(rt[i].T @ (target[key] - ct[i]), expected)
                p["reference_error_px"] = np.hypot(u - p["x"], v - p["y"])
                theirs.append(p["reference_error_px"])
                ours.append(p["error_px"])
        summary.update(reference_focal_px=expected[0], common_projections=len(ours),
                       common_rms_px=rms(ours), reference_common_rms_px=rms(theirs),
                       focal_error_px=abs(intrinsics[0] - expected[0]),
                       principal_error_px=np.linalg.norm(np.subtract(intrinsics[1:3], expected[1:3])),
                       distortion_max_abs=max(abs(row["difference"]) for row in values[3:]))
    for name, data in (("cameras", cameras), ("points", pairs), ("measurements", pixels), ("summary", [summary])):
        save(output / (name + ".csv"), data)
    save_cloud(output / "aligned.ply", pairs)
    transform = dict(scale=scale, rotation=q.tolist(), translation=t.tolist())
    for name, data in (("sim3", transform), ("summary", summary)):
        (output / (name + ".json")).write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mode", required=True, choices=(*SOURCES, "auto"))
    parser.add_argument("--reference", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, help="defaults to FOLDER/comparison")
    parser.add_argument("--check", action="store_true", help="enforce the six-frame CPU regression limits")
    args = parser.parse_args()
    result = evaluate(args.folder, args.reference / (args.mode + ".json"), args.output or args.folder / "comparison")
    print(json.dumps(result, allow_nan=False, indent=2))
    if args.check:
        expected, rotation, point, maximum, pixel = {
            "masked": ((597, 1343, 442, 417, 894), 1e-5, 2e-5, 8e-5, 0.49),
            "bare": ((1794, 4334, 1051, 877, 1858), 2e-4, 4e-4, 1e-3, 0.092),
            "auto": ((1794, 4334, 995, 847, 1758), 5e-4, 5e-4, 1e-3, 0.106),
        }[args.mode]
        if (tuple(result[k] for k in ("tracks", "measurements", "assembled", "points", "projections")) != expected
                or not result["ordered_measurements_equal"] or result["missing"] or result["extra"]
                or result["retained_matches"] != 6220 or result["candidates"] != 11000
                or result["held_out_center_rmse"] >= 2e-7
                or result["center_rmse"] >= 1e-7 or result["rotation_rmse_deg"] >= rotation
                or result["point_rmse"] >= point or result["point_max"] >= maximum
                or result["rms_px"] >= pixel):
            raise SystemExit("Six-frame photo regression exceeded its bounds")
        if args.mode == "auto" and (
                result.get("focal_source") != "diagonal_prior" or result["consensus_pairs"]
                or result["common_projections"] != result["projections"]
                or abs(result["common_rms_px"] - result["reference_common_rms_px"]) >= 1e-5
                or result["focal_error_px"] >= 0.05 or result["principal_error_px"] >= 0.05
                or result["distortion_max_abs"] >= 2e-4):
            raise SystemExit("Automatic calibration disagrees with the uncalibrated reference")


if __name__ == "__main__":
    main()
