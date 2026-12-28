"""Create the eight-image translated JPEG fixtures used by plamatch_image_batch.

Pillow and NumPy are test-only dependencies. Consecutive images have a known
(+3, +2) pixel translation, applied before independent JPEG compression.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

SIZES = (512, 1024, 2048, 4096, 6144, 8192)


def scene(size: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(513 + size))
    field = np.zeros((size, size), dtype=np.int16)

    def layer(step: int, maximum: int) -> np.ndarray:
        count = (size + step - 1) // step
        base = rng.integers(0, maximum + 1, size=(count, count), dtype=np.uint8)
        return np.asarray(Image.fromarray(base).resize((size, size), Image.Resampling.BILINEAR))

    for step, weight in ((64, 62), (16, 84), (5, 146), (2, 46), (1, 12)):
        field += layer(step, weight)
    field -= 76
    rgb = np.empty((size, size, 3), dtype=np.uint8)
    for channel, step in enumerate((57, 31, 23)):
        rgb[:, :, channel] = np.clip(field + layer(step, 68) - 34, 0, 255)
    return rgb


def generate(folder: Path, size: int) -> None:
    base = scene(size)
    paths = []
    for i in range(8):
        image = base
        if i:
            image = np.zeros_like(base)
            image[2 * i:, 3 * i:] = base[:-2 * i, :-3 * i]
        path = folder / f"{size}-{i}.jpg"
        Image.fromarray(image).save(path, format="JPEG", subsampling=2, quality=90, progressive=False)
        print(path.name, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
        paths.append(path.name)
    (folder / f"{size}.txt").write_text("".join(name + "\n" for name in paths), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sizes", type=int, choices=SIZES, nargs="+", default=SIZES)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for side in args.sizes:
        generate(args.output, side)
