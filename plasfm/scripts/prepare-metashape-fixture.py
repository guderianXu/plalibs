"""Extract the six-view observation sets and the independent Metashape endpoint."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_tsv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        table = csv.writer(stream, delimiter="\t", lineterminator="\n")
        table.writerow(header)
        table.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Align Photos tests/data directory")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]
                        / "tests/data/metashape_alignment")
    parser.add_argument("--raw-only", action="store_true",
                        help="read only official_tracks.json and sensors.csv")
    args = parser.parse_args()
    source = args.data / "adaptive_mask_alignment_target"
    # Keep extraction of the unposed inputs independent of the BA snapshots,
    # including their membership lists and the final reconstruction.
    checksums = {
        "official_tracks.json": "38c37d8d1c62b813d72379a928fb4cbbde38bf7a9f7a7e16839d06a55a7b4ed1",
        "sensors.csv": "a705b4cad480d53eb04c668b76f190b46c9ce206265c1d398d9d908f15465109",
    }
    for name, expected in checksums.items():
        actual = hashlib.sha256((source / name).read_bytes()).hexdigest()
        if expected != actual:
            raise ValueError(f"Checksum mismatch for {name}")

    tracks = json.loads((source / "official_tracks.json").read_text())
    rows = []
    for record in sorted(map(int, tracks)):
        for image, x, y, scale in sorted(tracks[str(record)]):
            rows.append((len(rows), record, image, x, y, scale))
    if len(tracks) != 597 or len(rows) != 1343:
        raise ValueError("Unexpected observation counts")
    args.output.mkdir(parents=True, exist_ok=True)
    write_tsv(args.output / "observations.tsv",
              ["observation", "record", "image", "x", "y", "scale"], rows)
    with (source / "sensors.csv").open(encoding="utf-8-sig", newline="") as stream:
        sensors = list(csv.DictReader(stream))
    # 800 x 600 is the original frame size. The sensor table stores offsets.
    write_tsv(args.output / "images.tsv", ["image", "width", "height", "f", "cx", "cy", "k1"],
              ((i, 800, 600, s["f"], 400 + float(s["cx"]), 300 + float(s["cy"]), s["k1"])
               for i, s in enumerate(sensors)))
    if args.raw_only:
        return

    # Only the separate, assisted regression uses the recorded first BA membership.
    active = read_tsv(args.data / "adaptive_assembled_ba_target/input_observations.tsv")
    membership = {int(row["record"]) for row in active}
    for row in active:
        index = int(row["observation"])
        if rows[index] != (index, int(row["record"]), int(row["image"]), float(row["x"]),
                           float(row["y"]), float(row["scale"])):
            raise ValueError(f"Observation {index} does not match the BA input")
    if len(membership) != 442 or len(active) != 958 or sum(r[1] in membership for r in rows) != 958:
        raise ValueError("Unexpected assisted track membership")
    write_tsv(args.output / "assisted_tracks.tsv", ["record"], ((i,) for i in sorted(membership)))

    expected = json.loads((source / "SHA256.json").read_text())["official_metrics.json"]
    if hashlib.sha256((source / "official_metrics.json").read_bytes()).hexdigest() != expected:
        raise ValueError("Checksum mismatch for official_metrics.json")
    endpoint = json.loads((source / "official_metrics.json").read_text())
    cameras = []
    for index, camera in enumerate(endpoint["cameras"]):
        if not camera["aligned"] or camera["name"] != f"camera_{index:02d}":
            raise ValueError("Unexpected image order or alignment state")
        m = camera["transform"]
        cameras.append([index, *(row[3] for row in m[:3]), *(x for row in m[:3] for x in row[:3])])
    write_tsv(args.output / "reference_cameras.tsv",
              ["image", "cx", "cy", "cz", *(f"rcw{i}{j}" for i in range(3) for j in range(3))],
              cameras)
    write_tsv(args.output / "reference_points.tsv", ["record", "x", "y", "z"],
              ([p["id"], *p["coord"]] for p in endpoint["points"]))


if __name__ == "__main__":
    main()
