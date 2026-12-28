"""Exercise the two-process protocol and its output checks using the same static binary."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import compare_sift_cpu as compare


def read(path):
    with path.open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def run(exe, folder, *flags):
    subprocess.run([sys.executable, "-B", compare.__file__, "--before", exe, "--after", exe,
                    "--output", folder, "--sizes", "129", "--repeat", "2", "--matches", "1",
                    "--workers", "2", *flags], check=True, timeout=90)
    summary, = read(folder / "summary.csv")
    assert summary["before_runs"] == summary["after_runs"] == "4"
    return summary


def main():
    with tempfile.TemporaryDirectory() as path:
        root = Path(path)
        original = run(sys.argv[1], root / "plain")
        stepped = run(sys.argv[1], root / "steps", "--stages", "--interleave")
        assert all(original[k] == stepped[k] for k in compare.IDENTITY + compare.DETECTORS)
        assert "scale_speedup" not in original and float(stepped["scale_speedup"]) > 0
        samples = {}
        for label in ("before", "after"):
            rows = read(root / "steps" / f"129-2-steps-{label}.csv")
            assert [int(r["run"]) for r in rows] == list(range(5))
            samples[label] = rows
        order = sorted((int(r["step"]), label[0]) for label, rows in samples.items() for r in rows)
        # Warm up both processes, then switch the leading version every four samples.
        assert order == list(enumerate("ba" + "baab" + "abba"))
        assert {k: str(v) for k, v in compare.summarize("129", **samples).items()} == stepped

        for key, value in (("feature_hash", "changed"), ("matches", "-1"),
                           ("batch_ms", "nan"), ("scale_ms", "0"), ("describe_ms", "-1")):
            changed = samples["after"].copy()
            changed[-1] = {**changed[-1], key: value}
            try:
                compare.summarize("129", samples["before"], changed)
            except ValueError:
                continue
            raise AssertionError(f"accepted invalid {key}")


if __name__ == "__main__":
    main()
