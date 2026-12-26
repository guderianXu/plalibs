"""Independently check and export the six-view Sim(3) replay using NumPy."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from sim3_metrics import angle, fit, matrix, rms, rows, save, unique, unpack, vector


def read_reference(folder, intermediate=False):
    cameras, points = {}, {}
    prefix, rotation = ("input", "r") if intermediate else ("reference", "rcw")
    for row in rows(folder / f"{prefix}_cameras.tsv"):
        center = [float(row["c" + axis]) for axis in "xyz"]
        matrix = np.array([[float(row[f"{rotation}{i}{j}"]) for j in range(3)] for i in range(3)])
        unique(cameras, int(row["image"]), (center, matrix.T if intermediate else matrix))
    for row in rows(folder / f"{prefix}_points.tsv"):
        unique(points, int(row["record"]), np.array([float(row[v]) for v in "xyz"]))
    return unpack(cameras, points)


def read_export(path):
    cameras, points, calibrations = {}, {}, set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        kind, key, *values = line.split()
        x = np.array(values, dtype=float)
        if kind == "camera" and len(x) == 13:
            unique(cameras, int(key), (x[:3], x[3:12].reshape(3, 3)))
            calibrations.add(x[-1])
        elif kind == "point" and len(x) == 3:
            unique(points, int(key), x)
        else:
            raise ValueError(f"Bad export row in {path}")
    if len(calibrations) != 1 or not np.isfinite(next(iter(calibrations))):
        raise ValueError("Expected a single shared k1")
    return (*unpack(cameras, points), calibrations.pop())


def project(stage, observation, c, r, point, k1):
    image = int(observation["image"])
    x = r[image].T @ (point - c[image])
    if not x[2] > 0:
        raise ValueError(f"Non-positive depth in {stage}, observation {observation['observation']}")
    u = x[:2] / x[2]
    projected = [400, 300] + 700 * u * (1 + k1 * (u @ u))
    measured = np.array([float(observation[key]) for key in "xy"])
    return dict(stage=stage, **observation, depth=x[2], projected_x=projected[0],
                projected_y=projected[1], error_px=np.linalg.norm(projected - measured))


def compare(stage, estimate, reference, measurements, common, tables):
    c, r, points, k1 = estimate
    ct, rt, target = reference
    scale, q, t = fit(c, ct)
    tables["transforms"][stage] = dict(scale=scale, rotation=q.tolist(), translation=t.tolist())
    ca, ra = scale * c @ q.T + t, q @ r
    distances, angles = np.linalg.norm(ca - ct, axis=1), angle(ra, rt)
    pairs = [angle(r[i].T @ r[j], rt[i].T @ rt[j]) for i, j in itertools.combinations(range(6), 2)]
    errors = {}
    for key, point in sorted(points.items()):
        aligned = scale * (q @ point) + t
        if key in target:
            errors[key] = np.linalg.norm(aligned - target[key])
        tables["points"].append(dict(stage=stage, record=key, **vector("aligned_", aligned),
                                     **vector("reference_", target.get(key, [""] * 3)),
                                     error_3d=errors.get(key, ""), original_common=int(key in common)))
    if not common <= errors.keys():
        raise ValueError(f"{stage} lost original common point records")
    pixels = [project(stage, row, c, r, points[int(row["record"])], k1)
              for row in measurements if int(row["record"]) in points]
    if {int(row["record"]) for row in pixels} != points.keys():
        raise ValueError(f"Missing measured views in {stage}")
    tables["measurements"].extend(pixels)
    for i in range(6):
        local = [row["error_px"] for row in pixels if int(row["image"]) == i]
        tables["cameras"].append(dict(stage=stage, image=i, **vector("aligned_c", ca[i]),
                                      **vector("reference_c", ct[i]), center_error=distances[i],
                                      rotation_deg=angles[i], views=len(local), rms_px=rms(local),
                                      **matrix("aligned_rcw", ra[i]), **matrix("reference_rcw", rt[i])))
    ep = list(errors.values())
    shared = [row["error_px"] for row in pixels if int(row["record"]) in common]
    return dict(stage=stage, scale=scale, shared_k1=k1, cameras=len(c), center_rmse=rms(distances),
                center_max=max(distances), rotation_rmse_deg=rms(angles), rotation_max_deg=max(angles),
                relative_rotation_rmse_deg=rms(pairs), points=len(points), matched=len(ep),
                point_rmse=rms(ep), point_median=np.median(ep), point_p95=np.percentile(ep, 95),
                point_max=max(ep), worst_record=max(errors, key=errors.get), common=len(common),
                common_point_rmse=rms([errors[i] for i in sorted(common)]), measurements=len(pixels),
                rms_px=rms([row["error_px"] for row in pixels]), max_px=max(row["error_px"] for row in pixels),
                common_measurements=len(shared), common_rms_px=rms(shared))


def compare_raw(path, fixture, output):
    estimate = read_export(path)
    reference = read_reference(fixture)
    measurements = rows(fixture / "observations.tsv")
    raw = {int(row["record"]) for row in measurements}
    reconstructed, target = set(estimate[2]), set(reference[2])
    common = target & reconstructed
    if not common or not (reconstructed | target) <= raw:
        raise ValueError("Unmatched or unknown track records")
    tables = dict(cameras=[], points=[], measurements=[], transforms={})
    summary = compare("raw", estimate, reference, measurements, common, tables)
    for row in tables["points"]:
        row["matched"] = row.pop("original_common")
    summary.update(input_tracks=len(raw), input_observations=len(measurements),
                   reference_points=len(target), missing=len(target - reconstructed),
                   extra=len(reconstructed - target), precision=len(common) / len(reconstructed),
                   recall=len(common) / len(target),
                   scaled_rms=rms([row["error_px"] / float(row["scale"]) for row in tables["measurements"]]))
    tables["summary"] = [summary]
    tables["membership"] = [dict(record=i, reconstructed=int(i in reconstructed),
                                 reference=int(i in target)) for i in sorted(raw)]
    # This file is produced by the raw solver, with the same basename as
    # its geometry export. No upstream BA selection is needed for comparison.
    membership = path.with_suffix(".assembled.tsv")
    if membership.exists():
        records = [int(row["record"]) for row in rows(membership)]
        assembled = set(records)
        if not assembled <= raw or not assembled or len(records) != len(assembled):
            raise ValueError("Unexpected assembled track IDs")
        summary.update(assembled=len(assembled),
                       assembled_observations=sum(int(row["record"]) in assembled for row in measurements),
                       retained=len(reconstructed & assembled), removed=len(assembled - reconstructed),
                       recovered=len(reconstructed - assembled))
        for row in tables["membership"]:
            row["assembled"] = int(row["record"] in assembled)
            row["state"] = (("excluded", "recovered"), ("removed", "retained"))[
                row["assembled"]][row["reconstructed"]]
    output.mkdir(parents=True, exist_ok=True)
    transform = tables.pop("transforms")
    (output / "transforms.json").write_text(json.dumps(transform, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, records in tables.items():
        save(output / f"{name}.csv", records)
    print(json.dumps(summary, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path, help="raw reconstruction TSV, or assisted replay directory")
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[1] / "tests/data")
    parser.add_argument("--output", type=Path, help="defaults to EXPORTS/report")
    args = parser.parse_args()
    fixture = args.data / "metashape_alignment"
    if args.exports.is_file():
        compare_raw(args.exports, fixture, args.output or args.exports.with_name(args.exports.stem + "-report"))
        return
    reduced = args.data / "adaptive_assembled_subset"
    reference = read_reference(fixture)
    intermediate = read_reference(reduced, intermediate=True)
    measurements = rows(fixture / "observations.tsv")
    assisted = {row["record"] for row in rows(fixture / "assisted_tracks.tsv")}
    for row in measurements:
        row["active"] = str(int(row["record"] in assisted))
    original = rows(reduced / "input_observations.tsv")
    original_ids = {int(row["record"]) for row in original}
    common = original_ids & reference[2].keys()
    if (len(measurements), len(original), len(original_ids), len(common), len(reference[2])) != (1343, 98, 30, 25, 417):
        raise ValueError("Unexpected fixture or common record count")
    print("Original records absent from the final reference", sorted(original_ids - common))
    tables = dict(cameras=[], points=[], measurements=[], transforms={}, summary=[], intermediate=[])
    stages = ["small", "refined"]
    if (args.exports / "before.tsv").is_file():
        stages.insert(0, "before")
    for stage in stages:
        estimate = read_export(args.exports / f"{stage}.tsv")
        centers, _, points, _ = estimate
        expected = reference[2].keys() if stage == "refined" else original_ids
        if points.keys() != expected:
            raise ValueError(f"Unexpected record IDs in {stage}")
        data = measurements if stage == "refined" else original
        result = compare(stage, estimate, reference, data, common, tables)
        if result["measurements"] != (894 if stage == "refined" else 98):
            raise ValueError("Unexpected number of observed projections")
        tables["summary"].append(result)
        print(stage, "center %.10g   rotation %.10g deg   points %.10g (%d)   common %.10g   pixels %.9g" %
              (result["center_rmse"], result["rotation_rmse_deg"], result["point_rmse"],
               result["matched"], result["common_point_rmse"], result["rms_px"]))
        if stage != "refined":
            # A second coordinate system, kept out of the endpoint statistics.
            scale, q, t = fit(centers, intermediate[0])
            for key, point in sorted(points.items()):
                aligned = scale * (q @ point) + t
                target = intermediate[2][key]
                tables["intermediate"].append(dict(stage=stage, record=key, final_match=int(key in common),
                                                   **vector("aligned_", aligned), **vector("pre_ba_", target),
                                                   error_3d=np.linalg.norm(aligned - target)))
    output = args.output or args.exports / "report"
    output.mkdir(parents=True, exist_ok=True)
    transforms = tables.pop("transforms")
    (output / "transforms.json").write_text(json.dumps(transforms, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, table in tables.items():
        if name == "measurements":
            # The reduced table also has a local track index.
            for row in table:
                row.pop("local", None)
                row.setdefault("active", "1")
        save(output / f"{name}.csv", table)


if __name__ == "__main__":
    main()
