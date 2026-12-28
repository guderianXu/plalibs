"""Check stage timings, shifted-image truth and repeatable streamed SIFT output."""

import csv
import io
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from PIL import Image, ImageFile


def main() -> None:
    ImageFile.MAXBLOCK = max(ImageFile.MAXBLOCK, 1 << 20)
    exe = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        rng = random.Random(2026)
        scene = Image.frombytes("RGB", (127, 97), rng.randbytes(127 * 97 * 3))
        scene = scene.resize((321, 249), Image.Resampling.BILINEAR)
        inputs = []
        for i in range(4):
            image = Image.new("RGB", scene.size)
            image.paste(scene, (3 * i, 2 * i))
            path = root / f"影像 {i}.jpg"
            # Two sequential files in a row, a progressive one, then sequential again.
            image.save(path, quality=93, progressive=i == 2, subsampling=i % 3)
            inputs += ["--input", str(path)]

        manifest = root / "input.txt"
        manifest.write_bytes(("\ufeff" + "\r\n".join(Path(f).name for f in inputs[1::2])).encode("utf-8"))

        def run(*options: str, use_list: bool = False) -> dict:
            paths = ["--list", str(manifest)] if use_list else inputs
            proc = subprocess.run([str(exe), *paths, *options], capture_output=True, check=True, text=True)
            rows = list(csv.DictReader(io.StringIO(proc.stdout)))
            assert len(rows) == 1
            row = rows[0]
            assert int(row["images"]) == 4 and int(row["matches"]) > 0
            assert abs(float(row["total_ms"]) - float(row["ready_ms"]) - 2 * float(row["match_ms"])) < 0.00001
            if row["mode"] == "staged":
                assert abs(float(row["ready_ms"]) - float(row["read_ms"]) - float(row["extract_ms"])) < 0.00001
            else:
                assert row["read_ms"] == row["extract_ms"] == row["read_peak_mib"] == "NA"
            return row

        for root_sift in (False, True):
            base = ["--shift", "3", "2"] + (["--root"] if root_sift else [])
            dump = root / "matches.csv"
            serial = run(*base, "--readers", "1", "--workers", "1", "--correspondences", str(dump))
            assert serial["algorithm"] == ("rootsift" if root_sift else "sift")
            assert 0 < int(serial["correct075"]) <= int(serial["correct2"]) <= int(serial["matches"])
            with dump.open() as f:
                assert len(list(csv.DictReader(f))) == int(serial["matches"])
            for other in (run(*base, "--matches", "2"), run(*base, "--stream", "--readers", "1"),
                          run(*base, "--stream", "--readers", "3", use_list=True)):
                for key in ("detectors", "rows", "matches", "correct075", "correct2", "feature_hash", "match_hash"):
                    assert serial[key] == other[key], key
        unknown = run("--stream")
        assert unknown["correct075"] == unknown["correct2"] == "NA"
        for args in (inputs[:2], inputs + ["--workers", "7"], inputs + ["--stream", "--workers", "2"],
                     inputs + ["--readers", "-2"], inputs + ["--shift", "nan", "0"]):
            assert subprocess.run([str(exe), *args], capture_output=True).returncode == 1
    print("Image batch benchmark protocol and ordered/streamed SIFT results passed")


if __name__ == "__main__":
    main()
