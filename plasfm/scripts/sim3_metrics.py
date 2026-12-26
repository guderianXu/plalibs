"""Shared readers and camera-centre-only similarity metrics for the six-view replays."""

import csv

import numpy as np


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def save(path, data):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def unique(mapping, key, value):
    if key in mapping:
        raise ValueError(f"Duplicate ID {key}")
    mapping[key] = value


def unpack(cameras, points):
    if sorted(cameras) != list(range(6)) or not points:
        raise ValueError("Expected six camera indices 0–5 and a nonempty point set")
    c, r = map(np.array, zip(*(cameras[i] for i in range(6))))
    if not (np.isfinite(c).all() and np.isfinite(list(points.values())).all()
            and np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), rtol=0, atol=1e-8)
            and np.allclose(np.linalg.det(r), 1, rtol=0, atol=1e-8)):
        raise ValueError("Invalid camera frame or nonfinite 3D coordinates")
    return c, r, points


def fit(source, target):
    # Fit only centers. Neither point positions nor rotations enter this SVD.
    a, b = source - source.mean(0), target - target.mean(0)
    u, s, vt = np.linalg.svd(b.T @ a)
    if s[1] <= 3 * np.finfo(float).eps * s[0]:
        raise ValueError("Collinear centers cannot determine roll")
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    q = u @ vt
    scale = np.sum((a @ q.T) * b) / np.sum(a * a)
    if not (scale > 0 and np.linalg.det(q) > 0):
        raise ValueError("Expected a positive scale and a proper rotation")
    return scale, q, target.mean(0) - scale * (q @ source.mean(0))


def angle(a, b):
    half = np.linalg.norm(a - b, axis=(-1, -2)) / np.sqrt(8)
    return np.degrees(2 * np.arcsin(np.clip(half, 0, 1)))


def rms(errors):
    return np.sqrt(np.mean(np.square(errors)))


def vector(prefix, xyz):
    return {prefix + axis: value for axis, value in zip("xyz", xyz)}


def matrix(prefix, array):
    return {f"{prefix}{i}{j}": array[i, j] for i in range(3) for j in range(3)}
