"""Pack the two supplied six-photo Metashape endpoints for evaluation only.

Run once with an Align Photos tests/data directory. No measurement tables,
initial poses, calibration estimates or BA memberships are packaged as inputs.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct


SOURCES = {"bare": "guided_frame_alignment_target", "masked": "adaptive_mask_alignment_target"}
HERE = Path(__file__).resolve().parents[1] / "tests/data/photo_reference"


def fingerprint(measurements):
    """An unordered set of views, preserving the exact measured binary32 samples."""
    data = sorted(measurements)
    if (len(data) < 2 or len({r[0] for r in data}) != len(data)
            or any(i not in range(6) or not math.isfinite(x) or not math.isfinite(y)
                   or not math.isfinite(scale) or scale <= 0 for i, x, y, scale in data)):
        raise ValueError("Expected one finite measurement per distinct view")
    return hashlib.sha256(b"".join(struct.pack("<Ifff", *m) for m in data)).hexdigest()


def identify(tracks):
    """Break ties between indistinguishable orientation rows by occurrence only."""
    seen = Counter()
    keyed = {}
    for record, obs in sorted(tracks.items()):
        key = fingerprint(obs)
        keyed[record] = (key, seen[key])
        seen[key] += 1
    return keyed


def digest(keys):
    return hashlib.sha256(b"".join(bytes.fromhex(k) for k, _ in keys.values())).hexdigest()


def pack(source, mode, output):
    folder = source / SOURCES[mode]
    if mode == "bare":
        checks = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["sha256"]
    else:
        checks = json.loads((folder / "SHA256.json").read_text(encoding="utf-8"))
    originals = {}
    for name in ("official_metrics.json", "official_tracks.json"):
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != checks[name]:
            raise ValueError(f"Checksum mismatch for {folder / name}")
        originals[name] = json.loads(data)
    write_endpoint(output, mode, folder.name, originals["official_metrics.json"],
                   originals["official_tracks.json"], {name: checks[name] for name in originals})


def write_endpoint(output, mode, source, metrics, measurements, checks, calibration=None):
    tracks = {int(k): v for k, v in measurements.items()}
    keys = identify(tracks)
    if (set(tracks) != set(range(metrics["tracks"])) or len(metrics["cameras"]) != 6
            or any(not c["aligned"] or c["name"] != f"camera_{i:02d}"
                   for i, c in enumerate(metrics["cameras"]))):
        raise ValueError("Unexpected source image order, tracks or alignment state")
    # Keep only final geometry with opaque keys for physical correspondence.
    # No raw feature, pose estimate or selection record is needed to solve.
    # Count even discarded tracks. A surviving point can still have a duplicate
    # orientation in the raw set, although that orientation did not survive BA.
    counts = Counter(key[0] for key in keys.values())
    points = [[p["id"], *keys[p["id"]], counts[keys[p["id"]][0]], *p["coord"]]
              for p in metrics["points"]]
    if len({p[0] for p in points}) != len(points):
        raise ValueError("Duplicate reference point")
    header = dict(source=source, version=metrics["version"], sha256=checks,
                  ordered_track_digest=digest(keys), track_count=len(keys),
                  observation_count=sum(map(len, tracks.values())),
                  cameras=[c["transform"] for c in metrics["cameras"]])
    if calibration is not None:
        header["brown"] = calibration
    output.mkdir(exist_ok=True, parents=True)
    with (output / (mode + ".json")).open("w", encoding="utf-8", newline="\n") as stream:
        prefix = json.dumps(header, indent=2, allow_nan=False).removesuffix("\n}")
        stream.write(prefix + ',\n  "points": [\n')
        stream.write(",\n".join("    " + json.dumps(row, allow_nan=False) for row in points))
        stream.write("\n  ]\n}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    for scenario in SOURCES:
        pack(args.data, scenario, args.output)
