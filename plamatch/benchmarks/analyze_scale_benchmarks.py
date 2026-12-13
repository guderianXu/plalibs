"""Compare scale benchmark CSVs and summarize separate Nsight CUDA allocation/transfer traces."""

import argparse
import csv
import json
from pathlib import Path
import sqlite3
import statistics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--before', type=Path, required=True)
    parser.add_argument('--after', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--traces', type=Path, nargs='*', default=[])
    parser.add_argument('--memory-samples', type=Path, nargs='*', default=[])
    return parser.parse_args()


def rows(directory):
    result = {}
    for path in sorted(directory.glob('*.csv')):
        if 'profile' in path.stem or '-block' in path.stem or '-memory' in path.stem:
            continue
        with path.open(encoding='utf-8') as stream:
            entries = list(csv.DictReader(stream))
        if not entries or 'checksum' not in entries[0]:
            continue
        if len({row['checksum'] for row in entries}) != 1:
            raise RuntimeError(f'Unstable outputs: {path}')
        warm = [row for row in entries if int(row['run']) > 0]
        if not warm:
            raise RuntimeError(f'Missing warm samples: {path}')
        result[path.stem] = {'checksum': entries[0]['checksum'], 'cold': entries[0], 'samples': warm}
    return result


def summarize_trace(path):
    with sqlite3.connect(f'file:{path.resolve().as_posix()}?mode=ro', uri=True) as connection:
        tables = {row[0] for row in connection.execute("select name from sqlite_master where type='table'")}
        if 'CUDA_GPU_MEMORY_USAGE_EVENTS' not in tables:
            raise RuntimeError(f'Missing CUDA allocation tracing: {path}')
        devices = {}
        active = {}
        current = {}
        peak = {}
        # These trace events describe requested CUDA device/static allocations,
        # not all physical VRAM used by the CUDA context or display driver.
        for pid, device, context, address, count, operation in connection.execute(
                'select globalPid,deviceId,contextId,address,bytes,memoryOperationType '
                'from CUDA_GPU_MEMORY_USAGE_EVENTS where memKind in (2,5) order by start,rowid'):
            key = (pid, device, context, address)
            owner = (pid, device)
            if operation == 0:
                if key in active:
                    raise RuntimeError(f'Duplicate live allocation in {path}: {key}')
                active[key] = count
                current[owner] = current.get(owner, 0) + count
                peak[owner] = max(peak.get(owner, 0), current[owner])
            elif operation == 1:
                if key not in active:
                    raise RuntimeError(f'Unmatched deallocation in {path}: {key}')
                current[owner] -= active.pop(key)
            else:
                raise RuntimeError(f'Unknown memory operation in {path}: {operation}')
        for owner, count in peak.items():
            devices[f'{owner[0]}:{owner[1]}'] = {'traced_live_device_allocation_peak_bytes': count,
                                               'live_bytes_at_trace_end': current[owner]}
        pools = connection.execute('select max(localMemoryPoolSize),max(localMemoryPoolUtilizedSize) '
                                   'from CUDA_GPU_MEMORY_USAGE_EVENTS').fetchone()
        copies = connection.execute('select kind.label,count(*),sum(copy.bytes),sum(copy.end-copy.start)/1000000.0 '
                                    'from CUPTI_ACTIVITY_KIND_MEMCPY copy join ENUM_CUDA_MEMCPY_OPER kind '
                                    'on copy.copyKind=kind.id group by copy.copyKind order by copy.copyKind').fetchall()
        api = connection.execute('select name.value,count(*),sum(api.end-api.start)/1000000.0 '
                                 'from CUPTI_ACTIVITY_KIND_RUNTIME api join StringIds name on api.nameId=name.id '
                                 'group by api.nameId order by count(*) desc').fetchall()
        kernels = connection.execute('select name.value,count(*),sum(kernel.end-kernel.start)/1000000.0 '
                                     'from CUPTI_ACTIVITY_KIND_KERNEL kernel join StringIds name '
                                     'on kernel.demangledName=name.id group by kernel.demangledName '
                                     'order by sum(kernel.end-kernel.start) desc').fetchall()
        total_kernel_ms = sum(row[2] for row in kernels)
        return {'file': str(path), 'devices': devices, 'max_single_pool_reserved_bytes': pools[0],
                'max_single_pool_used_bytes': pools[1],
                'copies': [{'kind': row[0], 'calls': row[1], 'bytes': row[2], 'gpu_ms': row[3]} for row in copies],
                'api': {row[0]: {'calls': row[1], 'host_ms': row[2]} for row in api},
                'total_kernel_ms': total_kernel_ms,
                'kernels': [{'name': row[0], 'calls': row[1], 'gpu_ms': row[2]} for row in kernels]}


def main():
    args = parse_args()
    before, after = rows(args.before), rows(args.after)
    if not before or before.keys() != after.keys():
        raise RuntimeError('Case sets must be identical and nonempty')
    output = {'cases': {}, 'traces': [], 'sampled_memory': []}
    for name in before:
        old, new = before[name], after[name]
        if old['checksum'] != new['checksum']:
            raise RuntimeError(f'Features/matches changed in {name}')
        for field in ('width_a', 'height_a', 'width_b', 'height_b', 'max_keypoints', 'device'):
            if old['cold'][field] != new['cold'][field]:
                raise RuntimeError(f'Configuration changed in {name}: {field}')
        record = {'checksum': new['checksum'], 'features_a': int(new['cold']['features_a']),
                  'features_b': int(new['cold']['features_b']), 'matches': int(new['cold']['matches'])}
        for variant, source in (('before', old), ('after', new)):
            samples = source['samples']
            extraction = [(float(row['extract_a_ms']) + float(row['extract_b_ms'])) / 2 for row in samples]
            record[variant] = {'warm_samples': len(samples), 'extract_ms': statistics.median(extraction),
                               'extract_range_ms': [min(extraction), max(extraction)]}
            for field in ('match_ms', 'pair_ms', 'images_per_second', 'upload_api_ms', 'download_api_ms',
                          'upload_bytes', 'download_bytes', 'decode_or_generate_ms'):
                record[variant][field] = statistics.median(float(row[field]) for row in samples)
                if field in ('match_ms', 'pair_ms'):
                    record[variant][field.removesuffix('_ms') + '_range_ms'] = [
                        min(float(row[field]) for row in samples), max(float(row[field]) for row in samples)]
            record[variant]['cold_pair_ms'] = float(source['cold']['pair_ms'])
        record['extract_speedup'] = record['before']['extract_ms'] / record['after']['extract_ms']
        record['pair_speedup'] = record['before']['pair_ms'] / record['after']['pair_ms']
        output['cases'][name] = record
        print(f'{name}: extract {record["before"]["extract_ms"]:.2f} -> '
              f'{record["after"]["extract_ms"]:.2f} ms ({record["extract_speedup"]:.2f}x), '
              f'pair {record["pair_speedup"]:.2f}x; identical outputs')
    for directory in args.traces:
        for path in sorted(directory.glob('*.sqlite')):
            print('Analyzing', path.name, flush=True)
            trace = summarize_trace(path)
            sample_file = path.with_name(path.stem.removesuffix('-trace') + '-memory.gpu-memory.csv')
            if sample_file.is_file():
                with sample_file.open(encoding='utf-8') as stream:
                    samples = list(csv.reader(stream))
                valid = [row for row in samples if len(row) == 4 and row[2].strip().isdigit()]
                if not valid:
                    raise RuntimeError(f'Missing numeric memory samples: {sample_file}')
                trace['sampled_device_memory'] = {
                    'file': str(sample_file), 'requested_interval_ms': 100, 'samples': len(valid),
                    'peak_mib': max(int(row[2].strip()) for row in valid),
                    'first_mib': int(valid[0][2].strip())}
            output['traces'].append(trace)
    for directory in args.memory_samples:
        for path in sorted(directory.glob('*-memory.gpu-memory.csv')):
            name = path.name.removesuffix('-memory.gpu-memory.csv')
            with path.with_name(name + '-memory.csv').open(encoding='utf-8') as stream:
                measured = list(csv.DictReader(stream))
            if name not in after or len(measured) != 1 or measured[0]['checksum'] != after[name]['checksum']:
                raise RuntimeError(f'Memory run differs from accepted output: {path}')
            for field in ('width_a', 'height_a', 'width_b', 'height_b', 'max_keypoints', 'device'):
                if measured[0][field] != after[name]['cold'][field]:
                    raise RuntimeError(f'Memory run configuration changed: {path}: {field}')
            with path.open(encoding='utf-8') as stream:
                samples = [row for row in csv.reader(stream) if len(row) == 4 and row[2].strip().isdigit()]
            if not samples:
                raise RuntimeError(f'Missing numeric memory samples: {path}')
            output['sampled_memory'].append({
                'case': name, 'file': str(path), 'requested_interval_ms': 100, 'samples': len(samples),
                'first_mib': int(samples[0][2].strip()), 'peak_mib': max(int(row[2].strip()) for row in samples)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
