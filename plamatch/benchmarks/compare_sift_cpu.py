"""Compare two plamatch_sift_cpu binaries. Preserve raw runs and check all result signatures."""

import argparse
from contextlib import ExitStack
import csv
import io
import math
from pathlib import Path
from statistics import median
import subprocess

IDENTITY = ("algorithm", "width", "height", "images", "workers", "limit", "checks",
            "features_a", "features_b", "rows", "feature_hash", "matches", "correct", "match_hash")
DETECTORS = ("detectors_a", "detectors_b", "detectors")
STAGES = ("scale_ms", "select_ms", "orient_ms", "describe_ms")


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(case, before, after):
    data = before + after
    first = data[0]
    fields = IDENTITY
    if any(key in row for row in data for key in DETECTORS):
        if not all(key in row for row in data for key in DETECTORS):
            raise ValueError("use the same benchmark format for both binaries")
        fields += DETECTORS
    staged = any(key in row for row in data for key in STAGES)
    if staged and not all(key in row for row in data for key in STAGES):
        raise ValueError("use the same stage instrumentation for both binaries")
    for row in data:
        if any(row[key] != first[key] for key in fields):
            raise ValueError(f"{case} changed features, matches or benchmark settings")
        for key in ("batch_ms", "match_ms"):
            if not (math.isfinite(float(row[key])) and float(row[key]) > 0):
                raise ValueError(f"{case} invalid {key}")
        if staged:
            for key in STAGES:
                if not (math.isfinite(float(row[key])) and float(row[key]) >= 0):
                    raise ValueError(f"{case} invalid {key}")
            if not float(row["scale_ms"]):
                raise ValueError(f"{case} missing scale-space timing, use a static build")
    result = {"case": case, **{key: first[key] for key in fields}}
    n = int(first["images"])
    for label, rows in (("before", before), ("after", after)):
        warm = [r for r in rows if int(r["run"]) > 0]
        if not warm:
            raise ValueError("need at least one timed run")
        ms = median(float(r["batch_ms"]) for r in warm)
        result[label + "_runs"] = len(warm)
        result[label + "_batch_ms"] = round(ms, 6)
        result[label + "_ms_per_image"] = round(ms / n, 6)
        result[label + "_images_s"] = round(n * 1000 / ms, 6)
        result[label + "_match_ms"] = round(median(float(r["match_ms"]) for r in warm), 6)
        result[label + "_peak_mib"] = max(float(r["peak_mib"]) for r in rows)
        if staged:
            for key in STAGES:
                result[label + "_" + key] = round(median(float(r[key]) for r in warm), 6)
    for key in ("batch_ms", "match_ms"):
        result[key.removesuffix("_ms") + "_speedup"] = round(result["before_" + key] / result["after_" + key], 4)
    if staged:
        result["scale_speedup"] = round(result["before_scale_ms"] / result["after_scale_ms"], 4)
    return result


def interleave(args, common, case, workers):
    """Keep both input sets resident, but run only one timed sample at a time."""
    runs = {"before": [], "after": []}
    with ExitStack() as stack:
        processes = {}
        readers = {}
        for label in runs:
            cmd = [str(getattr(args, label).resolve()), *common, "--step"]
            proc = stack.enter_context(subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True))
            processes[label] = proc
            reader = csv.DictReader(proc.stdout)
            # The flushed header signals that input decoding is over. Wait
            # for both headers before letting either process start work.
            if not reader.fieldnames or "run" not in reader.fieldnames:
                raise ValueError(f"{label} did not start in --step mode")
            readers[label] = reader
        order = ["before", "after"]  # untimed warmup in each process
        for group in range(args.rounds * args.repeat):
            a, b = ("before", "after") if group % 2 == 0 else ("after", "before")
            order.extend((a, b, b, a))
        for step, label in enumerate(order):
            proc = processes[label]
            proc.stdin.write("\n")
            proc.stdin.flush()
            row = next(readers[label], None)
            if row is None or int(row["run"]) != len(runs[label]):
                raise ValueError(f"{case} missing sample at step {step} from {label}")
            runs[label].append({"step": step, **row})
        for label, proc in processes.items():
            proc.stdin.close()
            if next(readers[label], None) is not None or proc.wait() != 0:
                raise ValueError(f"{case} unexpected termination from {label}")
            save(args.output / f"{case}-{workers}-steps-{label}.csv", runs[label])
    return summarize(case, **runs)


def measure(args, size, workers):
    repeat = 2 * args.rounds * args.repeat if args.interleave else args.repeat
    common = ["--workers", str(workers), "--images", str(args.images), "--repeat", str(repeat),
              "--matches", str(args.matches), "--limit", str(args.limit), "--checks", str(args.checks)]
    if args.root:
        common.append("--root")
    if args.stages:
        common.append("--stages")
    if args.inputs:
        for path in args.inputs:
            common.extend(["--input", str(path)])
    else:
        common.extend(["--size", str(size)])
    case = "real" if args.inputs else str(size)
    if args.interleave:
        return interleave(args, common, case, workers)
    runs = {"before": [], "after": []}
    for i, label in enumerate(("before", "after", "after", "before") * args.rounds):
        cmd = [str(getattr(args, label).resolve()), *common]
        output = subprocess.check_output(cmd, text=True)
        rows = list(csv.DictReader(io.StringIO(output)))
        if [int(row["run"]) for row in rows] != list(range(args.repeat + 1)):
            raise ValueError(f"missing runs from {label}")
        save(args.output / f"{case}-{workers}-{i}-{label}.csv", rows)
        runs[label].extend(rows)
    return summarize(case, **runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("before", "after", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048, 4096, 6144, 8192])
    parser.add_argument("--workers", type=int, nargs="+", default=[1])
    parser.add_argument("--images", type=int, default=2)
    parser.add_argument("--inputs", nargs="+", type=Path)
    parser.add_argument("--root", action="store_true")
    parser.add_argument("--stages", action="store_true", help="record per-image CPU stage latency for static builds")
    parser.add_argument("--rounds", type=int, default=1, help="number of before/after/after/before cycles")
    parser.add_argument("--interleave", action="store_true",
                        help="alternate individual runs in two resident processes (requires --step support)")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--matches", type=int, default=3)
    parser.add_argument("--limit", type=int, default=4000)
    parser.add_argument("--checks", type=int, default=0)
    args = parser.parse_args()
    if args.repeat < 1 or args.rounds < 1:
        parser.error("set --repeat and --rounds to at least 1")
    if args.interleave and args.rounds * args.repeat > 50:
        parser.error("--interleave supports at most 100 timed runs per version")
    args.output.mkdir(exist_ok=True, parents=True)
    summary = []
    for size in ([0] if args.inputs else args.sizes):
        for workers in args.workers:
            result = measure(args, size, workers)
            summary.append(result)
            save(args.output / "summary.csv", summary)
            print(result["case"], workers, "workers, extraction", result["batch_speedup"],
                  "x, matching", result["match_speedup"], "x", flush=True)


if __name__ == "__main__":
    main()
