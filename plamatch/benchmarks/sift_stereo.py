"""Compare CPU SIFT output on rectified ETH3D pairs with local disparity ground truth."""

import argparse
import csv
import io
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image


def disparity(path):
    with path.open("rb") as stream:
        if stream.readline().strip() != b"Pf":
            raise ValueError(f"expected grayscale PFM in {path}")
        width, height = map(int, stream.readline().split())
        scale = float(stream.readline())
        if not np.isfinite(scale) or scale == 0:
            raise ValueError(f"invalid PFM scale in {path}")
        values = np.fromfile(stream, dtype="<f4" if scale < 0 else ">f4")
    return values.reshape(height, width)[::-1] * abs(scale)


def run(exe, scene, root, dump, checks):
    cmd = [str(exe.resolve()), "--repeat", "0", "--checks", str(checks), "--input", str(scene / "im0.png"),
           "--input", str(scene / "im1.png"), "--correspondences", str(dump)]
    if root:
        cmd.append("--root")
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    row, = csv.DictReader(io.StringIO(result.stdout))
    fields = ("algorithm", "checks", "width", "height", "features_a", "features_b", "matches", "feature_hash", "match_hash")
    return {key: row[key] for key in fields}, dump.read_bytes()


def evaluate(args, scene, tmp, root):
    reference, old = run(args.before, scene, root, tmp / "before.csv", args.checks)
    record, new = run(args.after, scene, root, tmp / "after.csv", args.checks)
    if record != reference or old != new:
        raise ValueError(f"outputs differ for {scene.name} {record['algorithm']}")
    folder = args.truth / scene.name
    disp = disparity(folder / "disp0GT.pfm")
    mask = np.array(Image.open(folder / "mask0nocc.png"))
    if mask.shape != disp.shape or mask.shape != (int(record["height"]), int(record["width"])):
        raise ValueError(f"image/ground truth dimensions differ for {scene.name}")
    errors = []
    for match in csv.DictReader(io.StringIO(new.decode())):
        x, y, u, v = (float(match[key]) for key in ("x1", "y1", "x2", "y2"))
        i, j = int(y + 0.5), int(x + 0.5)
        if not (0 <= i < disp.shape[0] and 0 <= j < disp.shape[1]):
            continue
        # Nearest left pixel. Avoid interpolating disparities across object boundaries.
        if mask[i, j] == 255 and np.isfinite(disp[i, j]):
            errors.append(np.hypot(u - x + float(disp[i, j]), v - y))
    error = np.array(errors)
    return {"scene": scene.name, **record, "evaluated": len(error),
            "within_1px": int((error <= 1).sum()), "within_2px": int((error <= 2).sum()),
            "median_px": round(float(np.median(error)), 6) if errors else "NA"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "images", "truth", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--checks", type=int, default=0, help="0 for exact search or a KD-tree budget of at least 2")
    args = parser.parse_args()
    if args.checks < 0 or args.checks == 1:
        parser.error("--checks must be 0 or at least 2")
    scenes = sorted(p.parent for p in args.images.glob("*/im0.png"))
    if not scenes:
        raise ValueError("no scene folders found")
    rows = []
    with tempfile.TemporaryDirectory() as scratch:
        for scene in scenes:
            for root in (False, True):
                rows.append(evaluate(args, scene, Path(scratch), root))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for algorithm in ("sift", "rootsift"):
        subset = [r for r in rows if r["algorithm"] == algorithm]
        print(algorithm, len(subset), "pairs",
              {key: sum(int(r[key]) for r in subset) for key in ("matches", "evaluated", "within_1px", "within_2px")})


if __name__ == "__main__":
    main()
