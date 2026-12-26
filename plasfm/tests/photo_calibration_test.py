"""End-to-end self-calibration on independently rendered, observable scenes.

Run with the photos executable and optionally one of the focal lengths. Only
the six generated PGM paths and an empty output path go to the solver. The
analytic cameras and the lens model stay in this evaluator's memory.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sim3_metrics import angle, fit, rms, rows


WIDTH, HEIGHT = 640, 480
LENSES = {424: (-0.135, 0.043), 572: (-0.06, 0.009), 927: (0.032, -0.011)}
CENTERS = np.array([[-0.83, 0.23, 0.05], [-0.47, -0.56, -0.2], [0.38, -0.49, 0.21],
                    [0.98, -0.05, -0.12], [0.62, 0.68, 0.07], [-0.38, 0.64, 0.08]])


def camera_rotation(yaw, pitch, roll):
    y, x, z = np.deg2rad([yaw, pitch, roll])
    c, s = np.cos, np.sin
    return (np.array([[c(z), -s(z), 0], [s(z), c(z), 0], [0, 0, 1]]) @
            np.array([[1, 0, 0], [0, c(x), -s(x)], [0, s(x), c(x)]]) @
            np.array([[c(y), 0, s(y)], [0, 1, 0], [-s(y), 0, c(y)]]))


ROTATIONS = np.array([camera_rotation(*angles) for angles in [
    (10, 4, 1), (5, -7, -2), (-6, -3, 0), (-11, 1, 3), (-7, 7, -1), (4, 6, 1)]])


def texture_at(texture, x, y):
    row, col = np.floor(y).astype(int), np.floor(x).astype(int)
    u, v = x - col, y - row
    h, w = texture.shape
    a = texture[row % h, col % w] * (1 - u) + texture[row % h, (col + 1) % w] * u
    b = texture[(row + 1) % h, col % w] * (1 - u) + texture[(row + 1) % h, (col + 1) % w] * u
    return (1 - v) * a + v * b


def render(folder, lens):
    focal, cx, cy, k1, k2, _, p1, p2 = lens
    v, u = np.mgrid[:HEIGHT, :WIDTH]
    a, b = (u + 0.5 - cx) / focal, (v + 0.5 - cy) / focal
    x, y = a, b
    for _ in range(10):
        r = x * x + y * y
        radial = 1 + r * (k1 + k2 * r)
        x, y = ((a - 2 * p1 * x * y - p2 * (r + 2 * x * x)) / radial,
                (b - p1 * (r + 2 * y * y) - 2 * p2 * x * y) / radial)
    rays = np.stack([x.ravel(), y.ravel(), np.ones_like(x).ravel()])
    rng = np.random.default_rng(20261111)
    textures = [rng.integers(0, 256, (512, 512), dtype=np.uint8) for _ in range(4)]
    paths = []
    for i, (center, rotation) in enumerate(zip(CENTERS, ROTATIONS)):
        direction = rotation @ rays
        image = np.zeros(WIDTH * HEIGHT, dtype=np.float32)
        # Far to near. The bounded patches introduce depth and occlusions.
        for level, depth in enumerate([6.4, 5.2, 4.35, 3.9]):
            x, y, _ = center[:, None] + (depth - center[2]) * direction / direction[2]
            if level == 0:
                mask = np.ones_like(image, dtype=bool)
            elif level == 1:
                mask = (x < -0.62) & (y < 0.51)
            elif level == 2:
                mask = (x >= 0.42) & (y > -0.33)
            else:
                mask = (x > -0.83) & (x < 0.38) & (y > -0.34) & (y < 0.95)
            x, y, tex = x[mask] * 41, y[mask] * 41, textures[level]
            image[mask] = (0.45 * texture_at(tex, x, y) + 0.32 * texture_at(tex, 0.52 * x, 0.52 * y)
                           + 0.23 * texture_at(tex, 2.7 * x, 2.7 * y))
        image = image.reshape(HEIGHT, WIDTH)
        for axis in (0, 1):
            image = image * 0.75 + 0.125 * (np.roll(image, 1, axis) + np.roll(image, -1, axis))
        paths.append(folder / f"frame_{i}.pgm")
        with paths[-1].open("wb") as stream:
            stream.write(f"P5\n{WIDTH} {HEIGHT}\n255\n".encode())
            stream.write(np.clip(np.round(image), 0, 255).astype("uint8").tobytes())
    return paths


def distortion(lens):
    # Evaluate induced displacements across the frame. Individual polynomial
    # coefficients are correlated, especially at small angles of view.
    f, cx, cy, k1, k2, k3, p1, p2 = lens
    v, u = np.mgrid[0:HEIGHT:13j, 0:WIDTH:17j]
    x, y = (u - cx) / f, (v - cy) / f
    r = x * x + y * y
    g = r * (k1 + r * (k2 + r * k3))
    return np.stack([f * (x * g + 2 * p1 * x * y + p2 * (r + 2 * x * x)),
                     f * (y * g + 2 * p2 * x * y + p1 * (r + 2 * y * y))], axis=2)


def check(binary, focal):
    expected = [focal, 323, 236, *LENSES[focal], 0, 0.0007, -0.0004]
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        images = render(folder, expected)
        out = folder / "result"
        subprocess.run([binary, "--output", out, "--require-geometric-focal", *images], check=True)
        init, = rows(out / "calibration.tsv")
        cameras = rows(out / "cameras.tsv")
        if (init["source"] != "geometry" or int(init["consensus_pairs"]) < 3
                or [int(row["image"]) for row in cameras] != list(range(6))):
            raise ValueError("Expected a geometric initialization and all six poses")
        fields = ("f", "ppx", "ppy", "k1", "k2", "k3", "p1", "p2")
        lens, = {tuple(float(row[k]) for k in fields) for row in cameras}
        centers = np.array([[float(row["c" + axis]) for axis in "xyz"] for row in cameras])
        rotations = np.array([[[float(row[f"rcw{i}{j}"]) for j in range(3)]
                               for i in range(3)] for row in cameras])
        scale, q, t = fit(centers, CENTERS)
        stats = dict(focal_true_px=focal, initial_px=float(init["initial_f_px"]), focal_px=lens[0],
                     focal_relative_error=abs(lens[0] / focal - 1),
                     principal_error_px=np.linalg.norm(np.subtract(lens[1:3], expected[1:3])),
                     k1=lens[3], k1_true=expected[3],
                     distortion_rms_px=rms(np.linalg.norm(distortion(lens) - distortion(expected), axis=-1)),
                     center_rmse=rms(np.linalg.norm(scale * centers @ q.T + t - CENTERS, axis=1)),
                     rotation_rmse_deg=rms(angle(q @ rotations, ROTATIONS)))
    print(json.dumps(stats, allow_nan=False))
    if (abs(stats["initial_px"] / focal - 1) >= 0.15 or stats["focal_relative_error"] >= 0.01
            or stats["principal_error_px"] >= 3 or stats["distortion_rms_px"] >= 0.5
            or stats["center_rmse"] >= 0.003 or stats["rotation_rmse_deg"] >= 0.35):
        raise ValueError("Geometric self-calibration failed its independent camera checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--focal", type=int, choices=LENSES, help="lens to simulate in the test renderer")
    args = parser.parse_args()
    for length in (LENSES if args.focal is None else [args.focal]):
        check(args.binary.resolve(), length)
