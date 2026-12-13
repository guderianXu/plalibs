"""Differential tests for native TIFF, BMP and PBM/PGM/PPM decoders.

Test-only dependencies: Pillow, NumPy, tifffile in the repository .venv.
Fixtures and output are created under --work-dir, then removed by TemporaryDirectory.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

import numpy as np
from PIL import Image
import tifffile

from test_codecs import run_decode


def preview(samples: np.ndarray, maximum: int = 255) -> bytes:
    pixels = np.asarray(samples, dtype=np.float64)
    if pixels.ndim == 2:
        pixels = np.repeat(pixels[:, :, None], 3, axis=2)
    return np.floor(pixels[:, :, :3] * (255 / maximum) + 0.5).astype('uint8').tobytes()


def gray_check(cli: Path, root: Path, name: str, encoded: bytes, expected: np.ndarray) -> None:
    source, output = root / (name + '.input'), root / (name + '.csv')
    source.write_bytes(encoded)
    result = subprocess.run([str(cli), 'gray', str(source), str(output)], capture_output=True)
    assert result.returncode == 0, (name, result.stderr)
    lines = output.read_text().splitlines()
    assert lines[0] == f'{expected.shape[1]},{expected.shape[0]}'
    actual = np.array([float(line) for line in lines[1:]])
    assert np.max(np.abs(actual - expected.ravel())) < 1.3e-7, name


def manual_tiff(samples: np.ndarray, *, endian: str = '<', predictor: bool = False,
                compression: int = 1, photo: int = 1, depth: int = 16) -> bytes:
    """Small independently packed classic TIFF, one strip, optional integer predictor."""
    height, width = samples.shape[:2]
    channels = samples.shape[2] if samples.ndim == 3 else 1
    encoded_samples = samples.astype(np.uint16 if depth == 16 else np.uint8)
    if predictor:
        encoded_samples = encoded_samples.copy()
        encoded_samples[:, 1:] = encoded_samples[:, 1:] - samples[:, :-1]
    payload = encoded_samples.astype(endian + ('u2' if depth == 16 else 'u1')).tobytes()
    if compression == 8:
        payload = zlib.compress(payload)
    tags = {256: width, 257: height, 258: depth, 259: compression, 262: photo,
            273: 0, 277: channels, 278: height, 279: len(payload), 284: 1, 317: 2 if predictor else 1}
    offset = 8 + 2 + len(tags) * 12 + 4
    tags[273] = offset
    result = (b'II' if endian == '<' else b'MM') + struct.pack(endian + 'HIH', 42, 8, len(tags))
    for tag, value in sorted(tags.items()):
        result += struct.pack(endian + 'HHII', tag, 4, 1, value)
    return result + struct.pack(endian + 'I', 0) + payload


def tiff_tests(cli: Path, root: Path) -> int:
    rng = np.random.default_rng(729)
    rgb = rng.integers(0, 256, (57, 71, 3), dtype=np.uint8)
    count = 0
    for mode in ['L', 'RGB', 'RGBA', 'P', '1']:
        image = Image.fromarray(rgb).convert(mode)
        for compression in ['raw', 'tiff_lzw', 'tiff_adobe_deflate', 'packbits']:
            stream = io.BytesIO()
            image.save(stream, format='TIFF', compression=compression)
            encoded = stream.getvalue()
            expected = image.convert('RGB').tobytes()
            if mode == 'P':
                # TIFF ColorMap uses the full 0..65535 range. Pillow writes entries as v<<8,
                # while its reader truncates them back; derive truth from the stored 16-bit map.
                with tifffile.TiffFile(io.BytesIO(encoded)) as reference:
                    table = reference.pages[0].colormap.T
                    expected = preview(table[np.asarray(image)], 65535)
            run_decode(cli, root, f'tiff-{mode}-{compression}', encoded, expected)
            count += 1
    # libtiff-generated JPEG with shared JPEGTables; compare against its independent decoder.
    for mode in ['L', 'RGB']:
        stream = io.BytesIO()
        Image.fromarray(rgb).convert(mode).save(stream, format='TIFF', compression='jpeg', quality=95)
        encoded = stream.getvalue()
        decoded = run_decode(cli, root, 'tiff-jpeg-' + mode, encoded)
        expected = np.array(Image.open(io.BytesIO(encoded)).convert('RGB'), dtype=float)
        actual = np.frombuffer(decoded, dtype=np.uint8).reshape(expected.shape).astype(float)
        assert np.abs(actual - expected).mean() < 2.0
        count += 1
    gray = rng.integers(0, 65536, (35, 37), dtype=np.uint16)
    gray[0, :2] = [503, 504]
    for endian in ['<', '>']:
        for predictor in [False, True]:
            for compression in [1, 8]:
                name = f'tiff16-{endian == "<"}-{predictor}-{compression}'
                encoded = manual_tiff(gray, endian=endian, predictor=predictor, compression=compression)
                run_decode(cli, root, name, encoded, preview(gray, 65535))
                gray_check(cli, root, name, encoded, gray.astype(float) / 65535)
                count += 1
        for big in [False, True]:
            for tile in [None, (16, 16)]:
                stream = io.BytesIO()
                tifffile.imwrite(stream, gray, byteorder=endian, bigtiff=big, tile=tile, rowsperstrip=7,
                                 metadata=None, extratags=[(33550, 'd', 3, (1, 1, 0), False)])
                encoded = stream.getvalue()
                name = f'tiff-layout-{endian == "<"}-{big}-{tile is not None}'
                run_decode(cli, root, name, encoded, preview(gray, 65535))
                gray_check(cli, root, name, encoded, gray.astype(float) / 65535)
                count += 1
    for planar in [False, True]:
        for tile in [None, (16, 16)]:
            stream = io.BytesIO()
            array = np.moveaxis(rgb, 2, 0) if planar else rgb
            tifffile.imwrite(stream, array, photometric='rgb', planarconfig='separate' if planar else 'contig',
                             tile=tile, rowsperstrip=11, metadata=None)
            run_decode(cli, root, f'tiff-rgb-{planar}-{tile is not None}', stream.getvalue(), rgb.tobytes())
            count += 1
    for depth in [8, 16]:
        data = rng.integers(0, 1 << depth, (31, 29, 3), dtype=np.uint16 if depth == 16 else np.uint8)
        for endian in ['<', '>']:
            encoded = manual_tiff(data, endian=endian, predictor=True, compression=8, photo=2, depth=depth)
            run_decode(cli, root, f'tiff-rgb-predictor-{depth}-{endian == "<"}', encoded,
                       preview(data, (1 << depth) - 1))
            expected = np.sum(data.astype(float) / ((1 << depth) - 1) * [0.299, 0.587, 0.114], axis=2)
            gray_check(cli, root, f'tiff-rgb-gray-{depth}-{endian == "<"}', encoded, expected)
            count += 1
    stream = io.BytesIO()
    with tifffile.TiffWriter(stream) as writer:
        writer.write(rgb, photometric='rgb', metadata=None)
        writer.write(255 - rgb, photometric='rgb', metadata=None)
    run_decode(cli, root, 'tiff-first-page', stream.getvalue(), rgb.tobytes())
    count += 1
    for name, data in [('float', gray.astype(np.float32)), ('signed', gray.astype(np.int16))]:
        stream = io.BytesIO()
        tifffile.imwrite(stream, data, metadata=None)
        run_decode(cli, root, 'unsupported-' + name, stream.getvalue(), error=True)
    valid = manual_tiff(gray)
    for size in [0, 2, 7, 20, len(valid) - 1]:
        run_decode(cli, root, 'truncated-tiff-' + str(size), valid[:size], error=True)
    broken = bytearray(valid)
    struct.pack_into('<I', broken, 4, 0xfffffff0)
    run_decode(cli, root, 'bad-ifd', broken, error=True)
    run_decode(cli, root, 'unsupported-compression', manual_tiff(gray, compression=4), error=True)
    return count


def bmp_header(width: int, height: int, bits: int, payload: bytes, compression: int = 0,
               palette: bytes = b'', masks: bytes = b'') -> bytes:
    offset = 54 + len(palette) + len(masks)
    return (b'BM' + struct.pack('<IHHI', offset + len(payload), 0, 0, offset) +
            struct.pack('<IiiHHIIiiII', 40, width, height, 1, bits, compression, len(payload), 0, 0,
                        len(palette) // 4, 0) + masks + palette + payload)


def bmp_tests(cli: Path, root: Path) -> int:
    rng = np.random.default_rng(61)
    rgb = rng.integers(0, 256, (19, 23, 3), dtype=np.uint8)
    for mode in ['1', 'L', 'P', 'RGB', 'RGBA']:
        image = Image.fromarray(rgb).convert(mode)
        stream = io.BytesIO()
        image.save(stream, format='BMP')
        run_decode(cli, root, 'bmp-' + mode, stream.getvalue(), image.convert('RGB').tobytes())
    expected = bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255])
    raw24 = bytes([0, 0, 255, 0, 255, 0, 0, 0, 255, 0, 0, 255, 255, 255, 0, 0])
    run_decode(cli, root, 'bmp-topdown', bmp_header(2, -2, 24, raw24), expected)
    core = b'BM' + struct.pack('<IHHI', 42, 0, 0, 26) + struct.pack('<IHHHH', 12, 2, 2, 1, 24)
    run_decode(cli, root, 'bmp-core', core + raw24[8:] + raw24[:8], expected)
    masks = struct.pack('<III', 0xf800, 0x7e0, 0x1f)
    raw16 = struct.pack('<HHHH', 0xf800, 0x7e0, 0x1f, 0xffff)
    run_decode(cli, root, 'bmp-565', bmp_header(2, -2, 16, raw16, 3, masks=masks), expected)
    raw32 = bytes([0, 0, 255, 33, 0, 255, 0, 99, 255, 0, 0, 13, 255, 255, 255, 0])
    run_decode(cli, root, 'bmp32', bmp_header(2, -2, 32, raw32), expected)
    palette = bytes([0, 0, 0, 0, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0, 0])
    for bits in [4, 8]:
        # Bottom row absolute run (3 samples, word padding), top row encoded run and delta.
        absolute = bytes([3, 2, 1, 0]) if bits == 8 else bytes([0x32, 0x10])
        run = bytes([0, 3]) + absolute + bytes([0, 0, 1, 1 if bits == 8 else 0x10,
                                               0, 2, 1, 0, 1, 2 if bits == 8 else 0x20, 0, 1])
        wanted = bytes([255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 255, 0, 255, 0, 255, 0, 0])
        run_decode(cli, root, f'bmp-rle-{bits}', bmp_header(3, 2, bits, run, 1 if bits == 8 else 2, palette), wanted)
    for data in [bmp_header(2, -2, 16, raw16, 3, masks=bytes(12)), bmp_header(2, 2, 24, b'')]:
        run_decode(cli, root, 'bad-bmp', data, error=True)
    return 11


def pnm_tests(cli: Path, root: Path) -> int:
    bit_values = np.array([[0, 1, 0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 0, 1, 1, 0, 0]], dtype=np.uint8)
    run_decode(cli, root, 'p1', b'P1\n# comment\n9 2\n010110011\n101001100\n', preview(1 - bit_values, 1))
    packed = np.packbits(bit_values, axis=1).tobytes()
    run_decode(cli, root, 'p4', b'P4\r\n9 2\r\n' + packed, preview(1 - bit_values, 1))
    count = 2
    for kind in [2, 3, 5, 6]:
        for maximum in [15, 255, 4095, 65535]:
            channels = 3 if kind in [3, 6] else 1
            values = (np.arange(15 * channels).reshape(3, 5, channels) * 503) % (maximum + 1)
            values[0, :2, 0] = [min(503, maximum), min(504, maximum)]
            payload = (' '.join(str(v) for v in values.ravel()) + '\n').encode() if kind < 4 else values.astype(
                '>u2' if maximum > 255 else 'u1').tobytes()
            encoded = f'P{kind}\n#dimensions\n5 3\n{maximum}\n'.encode() + payload
            pixels = values[:, :, 0] if channels == 1 else values
            run_decode(cli, root, f'p{kind}-{maximum}', encoded, preview(pixels, maximum))
            expected = values[:, :, 0] / maximum if channels == 1 else np.sum(
                values / maximum * [0.299, 0.587, 0.114], axis=2)
            gray_check(cli, root, f'p{kind}-gray-{maximum}', encoded, expected)
            count += 1
    run_decode(cli, root, 'pnm-raster-whitespace', b'P5\n3 1\n255\n\n #', bytes([10]*3 + [32]*3 + [35]*3))
    for data in [b'P5\n2 2\n255\n', b'P2\n1 1\n255\n256', b'P6\n99999999 1\n255\n',
                 b'P4\n1 1\n', b'P2\n1 1\n0\n0', b'P5\n1 1\n255\n\0extra']:
        run_decode(cli, root, 'bad-pnm', data, error=True)
    return count + 1


def matching_tests(cli: Path, root: Path) -> None:
    # Different lossless containers must produce identical feature/match results.
    rng = np.random.default_rng(934)
    y, x = np.mgrid[:192, :192]
    image = np.full((192, 192), .1)
    for _ in range(130):
        cx, cy = rng.uniform(5, 187, 2)
        sigma, amplitude = rng.uniform(1.5, 6), rng.uniform(.1, .5)
        image += amplitude * np.exp(-((x-cx)**2 + (y-cy)**2) / (2*sigma*sigma))
    first = (np.clip(image, 0, 1) * 255).astype('uint8')
    second = np.full_like(first, 25)
    second[8:, 12:] = first[:-8, :-12]
    a, b, c = root / 'match.tif', root / 'match.bmp', root / 'match.pgm'
    Image.fromarray(first).save(a, compression='tiff_lzw')
    Image.fromarray(second).save(b)
    Image.fromarray(second).save(c)
    for algorithm in ['hct', 'sift']:
        results = []
        for target in [b, c]:
            output = root / f'{algorithm}-{target.suffix}.csv'
            result = subprocess.run([str(cli), algorithm, str(a), str(target), str(output)], capture_output=True)
            assert result.returncode == 0, result.stderr
            rows = np.loadtxt(output, delimiter=',', skiprows=1, ndmin=2)
            correct = np.hypot(rows[:, 4]-rows[:, 2]-12, rows[:, 5]-rows[:, 3]-8) < 1.5
            assert correct.sum() >= 15 and correct.mean() >= .85, (algorithm, correct.sum(), len(rows))
            results.append(rows)
        assert np.array_equal(*results), algorithm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cli', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='formats-', dir=args.work_dir) as directory:
        root = Path(directory)
        tiff_count = tiff_tests(args.cli.resolve(), root)
        bmp_count = bmp_tests(args.cli.resolve(), root)
        pnm_count = pnm_tests(args.cli.resolve(), root)
        matching_tests(args.cli.resolve(), root)
        print(f'Common formats passed: TIFF={tiff_count}, BMP={bmp_count}, PNM={pnm_count}; '
              'native 16-bit gray, malformed inputs and HCT/SIFT cross-format matching verified')


if __name__ == '__main__':
    main()
