"""Run native-size PlaMatch cases serially; optional separate Nsight memory/transfer captures."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--compare-exe', type=Path, help='Old executable; interleave old/new/new/old per case')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--sizes', type=int, nargs='*', default=[1024, 2048, 4096])
    parser.add_argument('--real-pair', type=Path, nargs=2, action='append', default=[])
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--max-keypoints', type=int, default=4000)
    parser.add_argument('--algorithm', choices=['hct', 'sift', 'both'], default='both')
    parser.add_argument('--execution', choices=['cpu', 'gpu'], default='gpu')
    parser.add_argument('--nsys', type=Path, help='Also capture each case separately with CUDA memory tracing')
    parser.add_argument('--profile-only', action='store_true')
    parser.add_argument('--sample-memory', action='store_true', help='Sample whole GPU memory in a separate run')
    parser.add_argument('--timeout', type=float, default=1800)
    return parser.parse_args()


def execute(command, path, timeout, monitor_memory=False):
    print('Running', path.name, flush=True)
    start = time.monotonic()
    monitor = None
    memory_log = None
    smi = shutil.which('nvidia-smi') if monitor_memory else None
    if monitor_memory and smi is None:
        raise RuntimeError('Memory sampling requires nvidia-smi on PATH')
    try:
        if smi:
            memory_log = path.with_suffix('.gpu-memory.csv').open('w', encoding='utf-8')
            monitor = subprocess.Popen([smi, '--query-gpu=timestamp,index,memory.used,utilization.gpu',
                                        '--id=0', '--format=csv,noheader,nounits', '-lms', '100'],
                                       stdout=memory_log, stderr=subprocess.DEVNULL)
        with path.with_suffix('.csv').open('w', encoding='utf-8', newline='') as out:
            with path.with_suffix('.log').open('w', encoding='utf-8') as err:
                result = subprocess.run(command, stdout=out, stderr=err, timeout=timeout, check=False)
    finally:
        if monitor is not None:
            monitor.terminate()
            try:
                monitor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()
        if memory_log is not None:
            memory_log.close()
    if result.returncode:
        raise RuntimeError(f'{path.name} failed ({result.returncode}); see {path.with_suffix(".log")}')
    print(f'Finished {path.name}: {time.monotonic() - start:.2f}s', flush=True)


def compare(args, exe, output, cases, algorithms):
    if args.repeat < 1:
        raise ValueError('Interleaved comparison requires at least one warm run per block')
    if args.nsys or args.profile_only or args.sample_memory:
        raise ValueError('Run profiling separately from the interleaved wall-clock comparison')
    programs = {}
    metadata = {}
    for variant, source in [('before', args.compare_exe.resolve(strict=True)), ('after', exe)]:
        directory = output / variant
        directory.mkdir()
        programs[variant] = directory / source.name
        shutil.copy2(source, programs[variant])
        metadata[variant] = hashlib.sha256(source.read_bytes()).hexdigest()
    (output / 'comparison-programs.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    for case, inputs in cases:
        for algorithm in algorithms:
            name = f'{case}-{algorithm}'
            collected = {'before': [], 'after': []}
            for slot, variant in enumerate(['before', 'after', 'after', 'before']):
                prefix = output / variant / f'{name}-block{slot}'
                execute([str(programs[variant]), *inputs, '--algorithm', algorithm,
                         '--max-keypoints', str(args.max_keypoints), '--execution', args.execution,
                         '--repeat', str(args.repeat)], prefix, args.timeout)
                with prefix.with_suffix('.csv').open(encoding='utf-8') as stream:
                    entries = list(csv.DictReader(stream))
                if len(entries) != args.repeat + 1 or len({row['checksum'] for row in entries}) != 1:
                    raise RuntimeError(f'Incomplete or inconsistent rows in {prefix}')
                if args.execution == 'gpu' and any(row['device'] != 'plamatrix:cuda:0' for row in entries):
                    raise RuntimeError(f'Expected CUDA device 0 in {prefix}')
                collected[variant].extend(entries)
            if len({row['checksum'] for group in collected.values() for row in group}) != 1:
                raise RuntimeError(f'Changed feature/match outputs in {name}')
            for variant, entries in collected.items():
                with (output / variant / f'{name}.csv').open('w', encoding='utf-8', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
                    writer.writeheader()
                    writer.writerows(entries)
    print('PASS interleaved comparison:', output, flush=True)


def main():
    args = parse_args()
    exe = args.exe.resolve(strict=True)
    if args.profile_only and not args.nsys:
        raise ValueError('--profile-only requires --nsys')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(exe, output / exe.name)
    exe = output / exe.name
    cases = [(f'synthetic-{size}', ['--size', str(size)]) for size in args.sizes]
    for i, pair in enumerate(args.real_pair):
        cases.append((f'real-{i}', ['--first', str(pair[0].resolve(strict=True)),
                                   '--second', str(pair[1].resolve(strict=True))]))
    if not cases:
        raise ValueError('Provide at least one size or real pair')
    algorithms = ['hct', 'sift'] if args.algorithm == 'both' else [args.algorithm]
    metadata = {'executable_sha256': hashlib.sha256(exe.read_bytes()).hexdigest(),
                'repeat': args.repeat, 'max_keypoints': args.max_keypoints,
                'execution': args.execution, 'cases': cases, 'algorithms': algorithms,
                'sample_memory': args.sample_memory, 'cuda_event_trace': False if args.nsys else None}
    (output / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    if args.compare_exe:
        compare(args, exe, output, cases, algorithms)
        return
    for case, inputs in cases:
        for algorithm in algorithms:
            common = [str(exe), *inputs, '--algorithm', algorithm, '--max-keypoints', str(args.max_keypoints),
                      '--execution', args.execution]
            name = f'{case}-{algorithm}'
            if not args.profile_only:
                execute([*common, '--repeat', str(args.repeat)], output / name, args.timeout)
                with (output / f'{name}.csv').open(encoding='utf-8') as stream:
                    rows = list(csv.DictReader(stream))
                if len(rows) != args.repeat + 1 or len({row['checksum'] for row in rows}) != 1:
                    raise RuntimeError(f'Incomplete or inconsistent rows in {name}')
                if args.execution == 'gpu' and any(row['device'] != 'plamatrix:cuda:0' for row in rows):
                    raise RuntimeError(f'Expected CUDA device 0 in {name}')
            if args.nsys:
                prefix = output / f'{name}-trace'
                execute([str(args.nsys.resolve(strict=True)), 'profile', '--trace=cuda', '--sample=none',
                         '--cpuctxsw=none', '--cuda-event-trace=false', '--cuda-memory-usage=true',
                         '--export=sqlite', '-o', str(prefix),
                         *common, '--repeat', '0'], output / f'{name}-profile', args.timeout)
            if args.sample_memory:
                execute([*common, '--repeat', '0'], output / f'{name}-memory', args.timeout, monitor_memory=True)
    print('PASS:', output, flush=True)


if __name__ == '__main__':
    main()
