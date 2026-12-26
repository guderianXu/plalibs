"""Build an offline, interactive six-camera report from completed evaluations."""

import argparse
import base64
import csv
import json
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
MODES = (("auto", "自动标定"), ("bare", "给定 700 px"), ("masked", "700 px + 掩膜"), ("hct", "普通 HCT"))
PLATFORMS = ("Windows · MSVC", "Linux · GCC")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def number(value):
    return float(value) if value != "" else None


def xyz(row, prefix):
    return [number(row[prefix + axis]) for axis in "xyz"]


def camera(row):
    return dict(i=int(row["image"]), count=int(row["views"]), rms=float(row["rms_px"]),
                error=float(row["center_error"]), angle=float(row["rotation_deg"]),
                c=xyz(row, "aligned_c"), ref=xyz(row, "reference_c"),
                rotation=[float(row[f"aligned_rcw{i}{j}"]) for i in range(3) for j in range(3)],
                refRotation=[float(row[f"reference_rcw{i}{j}"]) for i in range(3) for j in range(3)])


def load(folder, mode, label, comparison="comparison"):
    data = folder / comparison
    summary = read(data / "summary.json")
    cameras = [camera(row) for row in table(data / "cameras.csv")]
    calibration = table(folder / "cameras.tsv", delimiter="\t")[0]
    if (calibration["width"], calibration["height"]) != ("800", "600"):
        raise ValueError("Expected the six-photo fixture")
    points = {}
    for row in table(data / "points.csv"):
        key = int(row["record"])
        points[key] = dict(i=key, key=int(row["reference_record"]) if row["reference_record"] else None,
                           p=xyz(row, "aligned_"), ref=xyz(row, "reference_"),
                           error=number(row["error_3d"]), count=int(row["multiplicity"]),
                           refcount=int(row["reference_multiplicity"] or 0), obs=[])
    for row in table(data / "measurements.csv"):
        points[int(row["record"])]["obs"].append(
            [int(row["image"]), float(row["x"]), float(row["y"]), float(row["error_px"])])
    tracks = [[] for _ in range(summary["tracks"])]
    for row in table(folder / "observations.tsv", delimiter="\t"):
        tracks[int(row["record"])].append([int(row["image"]), float(row["x"]), float(row["y"])])
    pairs = [{k: int(v) for k, v in row.items()} for row in table(folder / "pairs.tsv", delimiter="\t")]
    assembled = [int(row["record"]) for row in table(folder / "assembled.tsv", delimiter="\t")]
    # The log is optional. If it is missing the viewer starts with the
    # most supported pair and makes no claim about initialization.
    log = folder.with_suffix(".log")
    seed = re.search(rb"source_seed_images=(\d+),(\d+)", log.read_bytes()) if log.exists() else None
    initial = list(map(int, seed.groups())) if seed else None
    if (len(points) != summary["points"] or len(cameras) != 6 or
            sum(len(p["obs"]) for p in points.values()) != summary["projections"] or
            any(len(p["obs"]) < 2 for p in points.values())):
        raise ValueError(f"Incomplete results in {data}")
    if comparison != "comparison":
        return dict(stats=summary, cameras=cameras, points=list(points.values()), sim=read(data / "sim3.json"))
    control, lens, stages = None, [], []
    if mode == "auto":
        lens = [dict(name=row["parameter"], value=float(row["estimated"]), ref=float(row["reference"]),
                     delta=float(row["difference"])) for row in table(data / "calibration.csv")]
        if log.exists():
            for tag, n, count, focal in re.findall(
                    rb"track_(growth|local_refined|final_refined) views=(\d+) points=(\d+) observations=\d+ f=([\d.]+)",
                    log.read_bytes()):
                stage = {"growth": f"注册 {int(n)} 台", "local_refined": "局部 BA",
                         "final_refined": "最终 BA"}[tag.decode()]
                stages.append(dict(stage=stage, points=int(count), f=float(focal)))
        if (folder / "vs-bare/summary.json").exists():
            control = load(folder, mode, label, "vs-bare")
            if (set(points) != {p["i"] for p in control["points"]}
                    or control["stats"]["focal_px"] != summary["focal_px"]):
                raise ValueError("Cross-comparison does not describe the same automatic reconstruction")
    return dict(label=label, mode=mode, stats=summary, cameras=cameras, points=list(points.values()),
                tracks=tracks, pairs=pairs, initial=initial, assembled=assembled,
                control=control, lens=lens, stages=stages,
                sim=read(data / "sim3.json"), pp=[float(calibration[k]) for k in ("ppx", "ppy")])


def experiment(folder, platform):
    runs = [load(folder / mode, mode, name) for mode, name in MODES
            if (folder / mode / "comparison/summary.json").exists()]
    if not runs:
        raise ValueError(f"No completed photo comparisons in {folder}")
    return dict(platform=platform, runs=runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="directory containing auto/, bare/, masked/ or hct/ results")
    parser.add_argument("--platform", default=PLATFORMS[0])
    parser.add_argument("--linux", type=Path, help="additional Linux GCC results")
    parser.add_argument("--images", type=Path, default=HERE.parent / "tests/data/six_photos/images")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    studies = [experiment(args.results, args.platform)]
    if args.linux:
        studies.append(experiment(args.linux, PLATFORMS[1]))
    sweep = []
    for f in (600, 700, 800, 960):
        folder = args.results / ("bare" if f == 700 else f"focal{f}")
        if (folder / "comparison/summary.json").exists():
            log = folder.with_suffix(".log")
            retry = log.exists() and b"track_calibration_retry" in log.read_bytes()
            sweep.append(dict(f=f, stats=read(folder / "comparison/summary.json"), retry=retry))
    pictures = [base64.b64encode((args.images / f"camera_{i:02d}.png").read_bytes()).decode() for i in range(6)]
    data = json.dumps(dict(studies=studies, sweep=sweep, photos=pictures),
                      allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    template = (HERE / "photo-report.html").read_text(encoding="utf-8")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(template.replace("/*RESULTS*/", data), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
