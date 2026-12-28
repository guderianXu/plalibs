"""Compare two Release HCT profilers in ABBA order, isolating each resolution."""

import argparse
import csv
from math import isfinite
from pathlib import Path
from statistics import median
import subprocess


def measure(exe, mode, repeat, size, path):
    # peakActiveBytes is a device-context lifetime high-water mark. Always start
    # a new process for each resolution; do not subtract different high-water marks.
    with path.open("w", encoding="utf-8", newline="") as output:
        subprocess.run([str(exe), mode, str(repeat), str(size)], check=True, stdout=output)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["run"]) for r in rows] != list(range(repeat + 1)):
        raise ValueError(f"{path}: missing iterations")
    for row in rows:
        elapsed = float(row["total_ms"])
        if int(row["size"]) != size or row["mode"] != mode or not isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"{path}: invalid measurement")
        if mode == "cpu":
            continue
        if int(row.get("cuda_peak_active_bytes") or 0) < size * size * 4:
            raise ValueError(f"{path}: missing CUDA tensor peak or smaller than input")
        if int(row["cuda_allocations"]) <= 0:
            raise ValueError(f"{path}: no CUDA Tensor allocations")
        if int(row["cuda_end_active_bytes"]) != 0:
            raise ValueError(f"{path}: CUDA Tensors still active after extraction")
    return rows


def compare(args, size):
    groups = {"before": [], "after": []}
    reference = None
    before_local = None
    for run, version in enumerate(("before", "after", "after", "before") * args.rounds):
        path = args.output / f"{args.mode}-{size}-{run}-{version}.csv"
        rows = measure(getattr(args, version), args.mode, args.repeat, size, path)
        last = rows[-1]
        signature = {key: last[key] for key in (
            "points", "rows", "hash", "shift_points", "shift_rows", "shift_hash",
            "correct", "matches", "match_hash")}
        if not all(signature.values()) or any(r[k] != last[k] for r in rows for k in ("points", "rows", "hash")):
            raise ValueError(f"{path}: incomplete or non-repeatable output")
        if reference is not None and signature != reference:
            changed = [k for k in signature if signature[k] != reference[k]]
            raise ValueError(f"{path}: changed fields {changed}")
        if "before_local" in last:
            if before_local is not None and before_local != last["before_local"]:
                raise ValueError(f"{path}: different pre-filter match count")
            before_local = last["before_local"]
            if int(before_local) < int(last["matches"]):
                raise ValueError(f"{path}: invalid pre-filter match count")
        reference = signature
        groups[version].extend(rows[1:])
    result = dict(size=size, **reference)
    if before_local is not None:
        result["before_local"] = before_local
    for version, samples in groups.items():
        for metric in ("total_ms", "gaussian_ms", "log_ms", "detect_ms", "selection_ms",
                       "orient_ms", "mldb_ms", "export_ms"):
            result[f"{version}_{metric}"] = median(float(r[metric]) for r in samples)
        if "input_check_ms" in samples[0]:
            # Older profilers did not time grayscale validation separately.
            checks = [float(r["input_check_ms"]) for r in samples]
            if any(not isfinite(t) or t < 0 for t in checks):
                raise ValueError(f"{version}: invalid input_check_ms")
            result[f"{version}_input_check_ms"] = median(checks)
        # Sum within each run for older profilers that materialized the response volume.
        result[f"{version}_laplacian_detect_ms"] = median(
            float(r["laplacian_detect_ms"]) if "laplacian_detect_ms" in r
            else float(r["log_ms"]) + float(r["detect_ms"]) for r in samples)
        if args.mode != "cpu":
            result[f"{version}_cuda_allocations"] = median(float(r["cuda_allocations"]) for r in samples)
            result[f"{version}_peak_mib"] = max(int(r["cuda_peak_active_bytes"]) for r in samples) / 2**20
        # Each process measures one match, after the last extraction.
        metrics = ("match_ms",) if args.mode == "cpu" else ("match_ms", "search_ms", "local_ms")
        for metric in metrics:
            if metric in samples[0]:
                values = [float(r[metric]) for r in samples if r["match_hash"]]
                if any(not isfinite(v) or v < 0 or (metric == "match_ms" and v == 0) for v in values):
                    raise ValueError(f"{version}: invalid {metric}")
                result[f"{version}_{metric}"] = median(values)
    result["speedup"] = result["before_total_ms"] / result["after_total_ms"]
    if "before_match_ms" in result and "after_match_ms" in result:
        result["match_speedup"] = result["before_match_ms"] / result["after_match_ms"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("before", "after", "output"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--repeat", type=int, default=3, help="extractions per process after warm-up")
    parser.add_argument("--rounds", type=int, default=1, help="ABBA cycles, two matches per version per cycle")
    parser.add_argument("--mode", choices=["cpu", "gpu", "gpu-match"], default="gpu",
                        help="CPU only, GPU extraction with CPU matching, or GPU extraction and matching")
    args = parser.parse_args()
    max_size = 8192 if args.mode == "cpu" else 4096
    if not 1 <= args.repeat <= 100 or args.rounds < 1 or any(not 64 <= size <= max_size for size in args.sizes):
        parser.error(f"repeat must be 1..100, rounds positive and sizes 64..{max_size}")
    args.before = args.before.resolve(strict=True)
    args.after = args.after.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"{args.mode}-summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for size in args.sizes:
            result = compare(args, size)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(result))
                writer.writeheader()
            writer.writerow(result)
            stream.flush()
            print(f"{size}: {result['before_total_ms']:.3f} -> {result['after_total_ms']:.3f} ms, "
                  f"{result['speedup']:.2f}x, identical feature and match hashes", flush=True)
            if "match_speedup" in result:
                correct, matches = int(result["correct"]), int(result["matches"])
                precision = f"{correct / matches:.2%}" if matches else "N/A"
                print(f"  Match: {result['before_match_ms']:.3f} -> {result['after_match_ms']:.3f} ms, "
                      f"{result['match_speedup']:.2f}x, {correct}/{matches} correct ({precision})", flush=True)


if __name__ == "__main__":
    main()
