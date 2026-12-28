"""Verify native decoders against generated PNG truth and Pillow/libjpeg outputs.

Requires Pillow in the repository .venv. Runtime PlaMatch does not use Pillow.
All generated images and CLI outputs live under --work-dir and are removed on success.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import zlib

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    return parser.parse_args()


def chunk(name: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))


def paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    da, db, dc = abs(p - a), abs(p - b), abs(p - c)
    return a if da <= db and da <= dc else b if db <= dc else c


def make_png(width: int, height: int, colour: int, depth: int, row_filter: int,
             interlace: bool, strategy: int = zlib.Z_DEFAULT_STRATEGY, level: int = 6) -> tuple[bytes, bytes]:
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[colour]
    maximum = (1 << depth) - 1
    palette = bytes(v for i in range(1 << min(depth, 8)) for v in ((i * 17) % 256, (i * 37) % 256, (i * 71) % 256))
    samples = [[[(x * 1109 + y * 2713 + c * 503 + (x * y) * 17) % (maximum + 1)
                 for c in range(channels)] for x in range(width)] for y in range(height)]
    expected = bytearray()
    for row in samples:
        for values in row:
            if colour == 3:
                expected.extend(palette[3 * values[0]:3 * values[0] + 3])
            else:
                for c in range(3):
                    value = values[c if colour in (2, 6) else 0]
                    expected.append((value * 255 + maximum // 2) // maximum)
    passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
              (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)] if interlace else [(0, 0, 1, 1)]
    raw = bytearray()
    for x0, y0, dx, dy in passes:
        if x0 >= width or y0 >= height:
            continue
        previous = b""
        for y in range(y0, height, dy):
            values = [v for x in range(x0, width, dx) for v in samples[y][x]]
            if depth == 16:
                row = b"".join(struct.pack(">H", v) for v in values)
            elif depth == 8:
                row = bytes(values)
            else:
                packed = bytearray((len(values) * depth + 7) // 8)
                for i, value in enumerate(values):
                    packed[i * depth // 8] |= value << (8 - depth - (i * depth) % 8)
                row = bytes(packed)
            if not previous:
                previous = bytes(len(row))
            bpp = max(1, (channels * depth + 7) // 8)
            raw.append(row_filter)
            for i, value in enumerate(row):
                left, up, corner = (row[i-bpp] if i >= bpp else 0), previous[i], (previous[i-bpp] if i >= bpp else 0)
                predictor = (0, left, up, (left+up)//2, paeth(left, up, corner))[row_filter]
                raw.append((value - predictor) % 256)
            previous = row
    compressor = zlib.compressobj(level, zlib.DEFLATED, 15, 8, strategy)
    compressed = compressor.compress(raw) + compressor.flush()
    encoded = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, colour, 0, 0, int(interlace)))
    if colour == 3:
        encoded += chunk(b"PLTE", palette)
    split = len(compressed) // 2
    encoded += chunk(b"IDAT", compressed[:split]) + chunk(b"IDAT", compressed[split:]) + chunk(b"IEND", b"")
    return encoded, bytes(expected)


def run_decode(cli: Path, root: Path, name: str, encoded: bytes, expected: bytes | None = None,
               error: bool = False) -> bytes:
    source, output = root / f"{name}.image", root / f"{name}.ppm"
    source.write_bytes(encoded)
    result = subprocess.run([str(cli), "decode", str(source), str(output)], capture_output=True)
    assert b"AddressSanitizer" not in result.stderr, result.stderr.decode(errors="replace")
    if error:
        assert result.returncode == 1, f"malformed input was accepted or crashed: {name}, exit={result.returncode}"
        return b""
    assert result.returncode == 0, f"{name}: {result.stderr.decode(errors='replace')}"
    data = output.read_bytes().split(b"\n", 3)[3]
    if expected is not None:
        assert data == expected, f"PNG mismatch {name}: {sum(a != b for a, b in zip(data, expected))} samples"
    return data


def exact_jpeg_gray(cli: Path, root: Path, source: Path, size: tuple[int, int], rgb: bytes) -> None:
    def f32(v: float) -> float:
        return struct.unpack("f", struct.pack("f", v))[0]

    out = root / "jpeg-gray.csv"
    subprocess.run([str(cli), "gray", str(source), str(out)], capture_output=True, check=True)
    header, *lines = out.read_text().splitlines()
    assert tuple(map(int, header.split(","))) == size and len(lines) * 3 == len(rgb)
    weights = list(map(f32, (0.299, 0.587, 0.114)))
    normalized = [f32(v / 255.0) for v in range(256)]
    for i, line in enumerate(lines):
        r, g, b = rgb[3*i:3*i+3]
        if r == g == b:
            expected = normalized[r]
        else:
            red, green, blue = (f32(normalized[v] * w) for v, w in zip((r, g, b), weights))
            expected = min(1.0, f32(f32(red + green) + blue))
        assert f32(float(line)) == expected, (i, r, g, b, line, expected)


def end_to_end(cli: Path, root: Path) -> None:
    rng = random.Random(72891)
    values = [0.1] * (256 * 256)
    for _ in range(190):
        cx, cy = rng.randrange(8, 248), rng.randrange(8, 248)
        sigma, amplitude = rng.uniform(1.5, 7.5), rng.uniform(0.1, 0.6)
        for y in range(max(0, cy - 24), min(256, cy + 25)):
            for x in range(max(0, cx - 24), min(256, cx + 25)):
                values[y*256+x] += amplitude * math.exp(-((x-cx)**2+(y-cy)**2)/(2*sigma*sigma))
    image = Image.frombytes("L", (256, 256), bytes(round(min(1, v)*255) for v in values))
    moved = Image.new("L", (256, 256), 26)
    moved.paste(image, (12, 8))
    a, b = root / "input.png", root / "shifted.jpg"
    image.save(a)
    moved.save(b, quality=97)
    for algorithm in ("hct", "sift"):
        output = root / f"{algorithm}.csv"
        process = subprocess.run([str(cli), algorithm, str(a), str(b), str(output)], capture_output=True)
        assert process.returncode == 0, process.stderr.decode(errors="replace")
        assert b"AddressSanitizer" not in process.stderr
        with output.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        correct = sum(math.hypot(float(r["x2"])-float(r["x1"])-12,
                                 float(r["y2"])-float(r["y1"])-8) < 1.5 for r in rows)
        assert correct >= 15 and correct >= 0.85*len(rows), (algorithm, len(rows), correct)
        print(f"CLI PNG/JPEG {algorithm}: {correct}/{len(rows)} known-shift matches", flush=True)
        verified = subprocess.run([str(cli), algorithm, str(a), str(b), str(output),
                                   "--verify", "h", "--threshold", "1.5", "--details"], capture_output=True)
        assert verified.returncode == 0 and b"verified=1" in verified.stdout, verified.stderr
        with output.open(newline="") as stream:
            inliers = list(csv.DictReader(stream))
        assert 15 <= len(inliers) <= len(rows)
        assert all(0 <= float(r["ratio"]) < 0.8 and int(r["first_descriptor"]) >= 0 for r in inliers)
        assert len({(r["first_detector"], r["second_detector"]) for r in inliers}) == len(inliers)
        if algorithm == "hct":
            filtered = subprocess.run([str(cli), algorithm, str(a), str(b), str(output),
                                       "--hct-contrast", "100"], capture_output=True)
            assert filtered.returncode == 0 and b"features=0,0" in filtered.stdout, filtered.stderr
            for bad in ("-1", "nan", "0.04xyz"):
                invalid = subprocess.run([str(cli), algorithm, str(a), str(b), str(output),
                                          "--hct-contrast", bad], capture_output=True)
                assert invalid.returncode != 0
        if algorithm == "sift":
            indexed = subprocess.run([str(cli), algorithm, str(a), str(b), str(output),
                                      "--sift-checks", "32"], capture_output=True)
            assert indexed.returncode == 0 and b"checks=32" in indexed.stdout, indexed.stderr
            for bad in ("1", "-2", "2.5"):
                invalid = subprocess.run([str(cli), algorithm, str(a), str(b), str(output),
                                          "--sift-checks", bad], capture_output=True)
                assert invalid.returncode != 0


def main() -> None:
    args = parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory(dir=args.work_dir, prefix="run-") as temporary:
        root = Path(temporary)
        for colour, depths in ((0, (1, 2, 4, 8, 16)), (2, (8, 16)), (3, (1, 2, 4, 8)), (4, (8, 16)), (6, (8, 16))):
            for depth in depths:
                for interlace in (False, True):
                    for row_filter in range(5):
                        encoded, expected = make_png(19, 17, colour, depth, row_filter, interlace)
                        run_decode(args.cli, root, f"png-{count}", encoded, expected)
                        count += 1
        for width, height in ((1, 1), (2, 3), (4, 1)):
            encoded, expected = make_png(width, height, 6, 8, 4, True)
            run_decode(args.cli, root, f"tiny-{count}", encoded, expected)
            count += 1
        for strategy, level in ((zlib.Z_FIXED, 6), (zlib.Z_DEFAULT_STRATEGY, 0), (zlib.Z_DEFAULT_STRATEGY, 9)):
            encoded, expected = make_png(257, 121, 2, 8, 4, False, strategy, level)
            run_decode(args.cli, root, f"deflate-{count}", encoded, expected)
            count += 1
        print(f"PNG: {count} exact comparisons passed", flush=True)
        encoded, expected = make_png(7, 5, 2, 8, 0, False)
        run_decode(args.cli, root, "中文照片", encoded, expected)
        jpeg_count = 0
        max_mean = 0.0
        for mode in ("L", "RGB"):
            for size in ((1, 1), (15, 17), (33, 27), (64, 48)):
                width, height = size
                image = Image.new(mode, size)
                image.putdata([(x*7+y*11) % 256 if mode == "L" else
                               ((x*7+y*3) % 256, (x*2+y*9) % 256, (x*5+y*5) % 256)
                               for y in range(height) for x in range(width)])
                for progressive in (False, True):
                    for subsampling in ((0,) if mode == "L" else (0, 1, 2)):
                        for restart in (0, 2):
                            source = root / "pillow.jpg"
                            image.save(source, quality=87, progressive=progressive, subsampling=subsampling,
                                       restart_marker_blocks=restart)
                            with Image.open(source) as reference:
                                expected = reference.convert("RGB").tobytes()
                            actual = run_decode(args.cli, root, f"jpeg-{jpeg_count}", source.read_bytes())
                            exact_jpeg_gray(args.cli, root, source, size, actual)
                            differences = [abs(a-b) for a, b in zip(actual, expected)]
                            assert len(actual) == len(expected)
                            mean, maximum = sum(differences) / len(differences), max(differences)
                            max_mean = max(max_mean, mean)
                            assert mean < 1.5 and maximum <= 12, (mode, size, progressive, subsampling, restart, mean, maximum)
                            jpeg_count += 1
        print(f"JPEG: {jpeg_count} Pillow/libjpeg comparisons passed; worst mean absolute error={max_mean:.4f}", flush=True)
        valid_png, _ = make_png(13, 9, 2, 8, 0, False)
        bad_png = bytearray(valid_png)
        bad_png[40] ^= 1
        run_decode(args.cli, root, "bad-crc", bytes(bad_png), error=True)
        ihdr = valid_png[16:29]
        compressed = bytearray()
        offset = 8
        while offset < len(valid_png):
            length = struct.unpack_from(">I", valid_png, offset)[0]
            if valid_png[offset+4:offset+8] == b"IDAT":
                compressed.extend(valid_png[offset+8:offset+8+length])
            offset += length+12
        raw = zlib.decompress(compressed)
        for name, stream in (("bad-filter", zlib.compress(bytes([5])+raw[1:])),
                             ("too-long", zlib.compress(raw+b"\x00")),
                             ("too-short", zlib.compress(raw[:-1])),
                             ("reserved-block", b"\x78\x9c\x07\x00\x00\x00\x00"),
                             ("bad-adler", bytes(compressed[:-1])+bytes([compressed[-1]^1]))):
            malformed = valid_png[:8]+chunk(b"IHDR", ihdr)+chunk(b"IDAT", stream)+chunk(b"IEND", b"")
            run_decode(args.cli, root, name, malformed, error=True)
        for length in (0, 1, 2, 7, 20, len(valid_png)-1):
            run_decode(args.cli, root, f"truncated-png-{length}", valid_png[:length], error=True)
        jpeg = (root / "pillow.jpg").read_bytes()
        for length in (2, 20, 150, len(jpeg)-2):
            run_decode(args.cli, root, f"truncated-jpeg-{length}", jpeg[:length], error=True)
        cmyk = root / "cmyk.jpg"
        Image.new("CMYK", (8, 8)).save(cmyk)
        run_decode(args.cli, root, "unsupported-cmyk", cmyk.read_bytes(), error=True)
        rng = random.Random(8912)
        for i in range(24):
            run_decode(args.cli, root, f"random-{i}", rng.randbytes(i*7+3), error=True)
        print("Malformed/truncated/unsupported input rejection passed", flush=True)
        end_to_end(args.cli, root)


if __name__ == "__main__":
    main()
