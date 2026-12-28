"""Run paired HCT CPU batches in ABBA order and verify feature and match signatures."""
import argparse
import csv
import io
import math
import os
import time
from pathlib import Path
from statistics import median, quantiles
import subprocess

ORDER = ("before", "after", "after", "before")
FEATURES = ("rows", "feature_hash", "first_hash", "last_hash")
MATCHES = ("matches", "correct", "match_hash")


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def wait_for_load(limit, timeout):
    """Windows only. Delay a launch under contention, without discarding any samples."""
    import ctypes
    from ctypes import byref, c_ulonglong

    def sample():
        idle, kernel, user = c_ulonglong(), c_ulonglong(), c_ulonglong()
        if not ctypes.windll.kernel32.GetSystemTimes(byref(idle), byref(kernel), byref(user)):
            raise OSError("GetSystemTimes failed")
        return idle.value, kernel.value + user.value

    start = time.monotonic()
    idle0, total0 = sample()
    while True:
        time.sleep(0.25)
        idle, total = sample()
        elapsed = time.monotonic() - start
        if total > total0:
            busy = 100 * (1 - (idle - idle0) / (total - total0))
            if busy <= limit or elapsed >= timeout:
                return round(elapsed, 3), round(busy, 2)
        elif elapsed >= timeout:
            return round(elapsed, 3), -1
        idle0, total0 = idle, total


def verify(rows, size, workers, images, repeat, pairs, reference):
    if [int(r["run"]) for r in rows] != list(range(repeat + 1)):
        raise ValueError("unexpected batch count or run order")
    for r in rows:
        if tuple(int(r[k]) for k in ("size", "workers", "images")) != (size, workers, images):
            raise ValueError("unexpected image set or concurrency")
        ms = float(r["batch_ms"])
        if not math.isfinite(ms) or ms <= 0 or not math.isclose(
                1000 * images / ms, float(r["images_s"]), rel_tol=1e-5):
            raise ValueError("invalid batch time or throughput")
        for key in FEATURES + (MATCHES if pairs and r is rows[-1] else ()):
            if not r[key] or reference.setdefault(key, r[key]) != r[key]:
                raise ValueError(f"changed {key} for {size} at {workers} callers, run {r['run']}")


def summary(size, workers, images, records, reference):
    result = dict(size=size, workers=workers, images=images, **reference)
    for version in ("before", "after"):
        all_rows = [r for r in records if r["version"] == version]
        warm = [r for r in all_rows if int(r["run"]) > 0]
        cold = [r for r in all_rows if int(r["run"]) == 0]
        final = [r for r in all_rows if r["run"] == all_rows[-1]["run"]]
        timings = [float(r["batch_ms"]) for r in warm]
        ms = median(timings)
        q1, _, q3 = quantiles(timings, n=4, method="inclusive")
        values = dict(samples=len(warm), batch_ms=ms, batch_q1_ms=q1, batch_q3_ms=q3,
                      images_s=1000 * images / ms, cold_ms=median(float(r["batch_ms"]) for r in cold))
        for key in ("mean_call_ms", "max_call_ms", "faults"):
            values[key] = median(float(r[key]) for r in warm)
        load = [float(r["background_pct"]) for r in warm if float(r["background_pct"]) >= 0]
        values["background_pct"] = median(load) if load else -1
        # High-water marks are process-wide. Use one final observation per process.
        for key in ("base_mib", "peak_mib", "resident_mib", "private_mib"):
            values[key] = median(float(r[key]) for r in final)
        values["max_peak_mib"] = max(float(r["peak_mib"]) for r in final)
        if "matches" in reference:
            values["pair_match_ms"] = median(float(r["match_ms"]) * 2 / images for r in final)
        for key, value in values.items():
            result[f"{version}_{key}"] = round(value, 6)
    for key in ("images_s", "batch_ms", "cold_ms", "peak_mib"):
        before, after = (result[f"{v}_{key}"] for v in ("before", "after"))
        result[key + "_change_pct"] = round(100 * (after / before - 1), 4) if before else ""
    cycles = {int(r["cycle"]) for r in records}
    result["faster_cycles"] = sum(
        median(float(r["batch_ms"]) for r in records if int(r["cycle"]) == c and
               r["version"] == "after" and int(r["run"])) <
        median(float(r["batch_ms"]) for r in records if int(r["cycle"]) == c and
               r["version"] == "before" and int(r["run"])) for c in cycles)
    result["cycles"] = len(cycles)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory for raw CSV files and summary")
    parser.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048, 4096, 6144, 8192])
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--images", type=int, default=8)
    parser.add_argument("--inputs", type=Path, nargs="+", help="use real images in this order instead of synthetic sizes")
    parser.add_argument("--repeat", type=int, default=3, help="timed batches per process, after run zero")
    parser.add_argument("--rounds", type=int, default=2, help="ABBA cycles per setting")
    parser.add_argument("--no-pairs", action="store_true", help="skip the untimed final match check")
    parser.add_argument("--max-load", type=float, help="on Windows, wait for host CPU use at or below this percent")
    parser.add_argument("--max-wait", type=float, default=10, help="maximum seconds to wait per launch")
    args = parser.parse_args()
    if args.max_load is not None and (os.name != "nt" or not 0 <= args.max_load <= 100 or
                                      not 0.25 <= args.max_wait <= 3600):
        parser.error("--max-load requires Windows, 0..100 percent, and --max-wait 0.25..3600 seconds")
    sizes = [0] if args.inputs else args.sizes
    images = len(args.inputs) if args.inputs else args.images
    if args.rounds < 1 or args.repeat < 1 or args.repeat > 100:
        parser.error("rounds must be positive and repeat must be in 1..100")
    if not 1 <= images <= 64 or min(args.workers) < 1 or max(args.workers) > images:
        parser.error("use 1..64 images and 1..images worker threads")
    if len(set(sizes)) != len(sizes) or len(set(args.workers)) != len(args.workers):
        parser.error("duplicate sizes or worker counts")
    if not args.inputs and not all(64 <= size <= 8192 for size in sizes):
        parser.error("synthetic image size must be in 64..8192")
    if not args.no_pairs and images % 2:
        parser.error("use --no-pairs for an odd number of images")
    programs = {v: getattr(args, v).resolve(strict=True) for v in ("before", "after")}
    inputs = [str(path.resolve(strict=True)) for path in args.inputs or []]
    args.output.mkdir(parents=True, exist_ok=False)
    results, launches = [], []
    for size in sizes:
        reference = {}
        for workers in args.workers:
            options = ["--workers", str(workers), "--repeat", str(args.repeat)]
            if inputs:
                for path in inputs:
                    options.extend(["--input", path])
            else:
                options.extend(["--size", str(size), "--images", str(images)])
            if not args.no_pairs:
                options.append("--pairs")
            records = []
            for index, version in enumerate(ORDER * args.rounds):
                name = f"{size}-{workers}-{index}-{version}.csv"
                if args.max_load is not None:
                    waited, busy = wait_for_load(args.max_load, args.max_wait)
                    launches.append(dict(file=name, waited_s=waited, busy_before_pct=busy))
                    write_table(args.output / "launches.csv", launches)
                data = subprocess.check_output([str(programs[version]), *options])
                (args.output / name).write_bytes(data)
                rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
                verify(rows, size, workers, images, args.repeat, not args.no_pairs, reference)
                records.extend(dict(version=version, cycle=index // 4, **row) for row in rows)
            result = summary(size, workers, images, records, reference)
            results.append(result)
            write_table(args.output / "summary.csv", results)
            print(f"{size or 'photos'} / {workers} callers, {images} images, "
                  f"{result['before_images_s']:.2f} -> {result['after_images_s']:.2f} images/s, "
                  f"{result['before_peak_mib']:.0f} -> {result['after_peak_mib']:.0f} MiB peak", flush=True)


if __name__ == "__main__":
    main()
