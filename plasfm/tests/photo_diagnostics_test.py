"""Exercise actual ID conversion and disjoint coordinate systems in the photo CLI."""
import csv
import pathlib
import subprocess
import sys
import tempfile

exe, folder = sys.argv[1:3]
photos = sorted(pathlib.Path(folder).glob("camera_*.png"))
assert len(photos) == 6


def failure_details(run):
    return (f"CLI exit {run.returncode} (0x{run.returncode & 0xffffffff:08X})\n"
            f"stdout:\n{run.stdout}\nstderr:\n{run.stderr}")


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


with tempfile.TemporaryDirectory() as directory:
    root = pathlib.Path(directory)
    graph = root / "graph.txt"
    graph.write_text("1 2\n1 3\n2 3\n4 5\n4 6\n5 6\n", encoding="ascii")
    out = root / "split"
    run = subprocess.run([exe, "--output", out, "--pairs", graph, "--focal-px", "700",
                          "--fixed-intrinsics", "--recover-components", *photos],
                         capture_output=True, text=True)
    assert run.returncode == 1 and "registered=6/6" in run.stdout, failure_details(run)
    assert "status=PartialSuccess" in run.stdout
    assert len([line for line in run.stdout.splitlines() if line.startswith("registered=")]) == 1
    assert "independent_components=2" in run.stdout
    lines = dict(line.split("=", 1) for line in run.stdout.splitlines() if line.startswith("seed_"))
    ids = list(map(int, lines["seed_image_ids_1based"].split(",")))
    indices = list(map(int, lines["seed_image_indices_0based"].split(",")))
    assert all(i == j + 1 for i, j in zip(ids, indices))
    assert lines["seed_filenames"].split(",") == [photos[j].name for j in indices]
    assert not (out / "cameras.tsv").exists() and not (out / "points.tsv").exists()
    cameras = rows(out / "components.tsv")
    assert len(cameras) == 6
    groups = {}
    for c in cameras:
        i = int(c["image_id_1based"])
        assert c["filename"] == photos[i - 1].name
        groups.setdefault(c["component"], set()).add(i)
    assert sorted(groups.values(), key=min) == [{1, 2, 3}, {4, 5, 6}]
    for group, ids in groups.items():
        model = out / ("component_" + group)
        assert {int(c["image"]) + 1 for c in rows(model / "cameras.tsv")} == ids
        assert all(float(c["f"]) == 700 for c in rows(model / "cameras.tsv"))
        assert len(rows(model / "points.tsv")) > 10
        assert not (model / "observations.tsv").exists()
        assert {int(c["image"]) + 1 for c in rows(model / "projections.tsv")} == ids
    attempts = rows(out / "attempts.tsv")
    assert len(attempts) >= 3
    assert all(float(row["elapsed_s"]) > 0 and row["method"] for row in attempts)
    history = rows(out / "attempt_failures.tsv")
    assert len(history) >= 3
    for row in history:
        assert row["filename"] == photos[int(row["image_id_1based"]) - 1].name
        assert row["pnp_attempted"] == "0" and row["geometric_inliers"] == ""
        assert row["reason"] == "insufficient_2d_3d"
    link, = rows(out / "component_merges.tsv")
    assert link["reason"] == "disconnected" and link["accepted"] == "0"
    assert int(link["shared_tracks"]) == 0
    assert link["forward_image_id_1based"] == link["reverse_image_id_1based"] == ""
    assert link["forward_filename"] == link["reverse_filename"] == ""
    assert all("seed_partner_filename" in row for row in history)
    assert not rows(out / "registration.tsv")
    calibrations = rows(out / "calibration_groups.tsv")
    assert len(calibrations) == 2
    assert all(g["limit_mask"] == "0" * 13 for g in calibrations)
    assert all(g["confidence"] == "low" and "few_views" in g["reasons"] and
               float(g["relative_drift"]) == 0 for g in calibrations)

    guarded = root / "guarded"
    run = subprocess.run([exe, "--output", guarded, "--max-focal-drift", "0", *photos],
                         capture_output=True, text=True)
    assert run.returncode == 1 and "status=QualityRejected" in run.stdout, failure_details(run)
    assert "focal_drift_exceeded" in run.stdout
    assert not (guarded / "cameras.tsv").exists()
    g, = rows(guarded / "calibration_groups.tsv")
    assert g["confidence"] == "low" and "diagonal_prior" in g["reasons"]
    assert abs(float(g["relative_drift"]) - (float(g["final_f_px"]) / float(g["initial_f_px"]) - 1)) < 1e-10
