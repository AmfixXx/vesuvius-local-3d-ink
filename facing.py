"""Estimate the sense of the sheet normal from one local CT cube.

Axes Z, Y, X. The long direction of a roll is approximately Z. No coordinates,
neighbouring crops, centre line, mesh, ink labels, or learned parameters.
Orientation is purely geometric. See README for failure cases.
"""

from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def check(cube):
    if cube.shape != (256, 256, 256) or cube.dtype != np.uint8:
        raise ValueError("Expected one uint8 256 x 256 x 256 cube in ZYX order")


@lru_cache(maxsize=1)
def _window():
    x = np.arange(64, dtype="f") - 31.5
    r2 = x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2
    return np.exp(-r2 / (2 * 14**2)).reshape(-1, 1)


def basis(cube):
    """Return the unsigned local frame (rows n, y, x) and tensor anisotropy."""
    check(cube)
    t = cube[64:192, 64:192, 64:192]
    t = t.reshape(64, 2, 64, 2, 64, 2).mean((1, 3, 5), dtype="f")
    g = np.stack(np.gradient(gaussian_filter(t, 1.6)), axis=-1).reshape(-1, 3)
    values, vectors = np.linalg.eigh((g * _window()).T @ g)
    n = vectors[:, -1]
    n = n * np.sign(n[np.argmax(np.abs(n))])
    y = np.array([1.0, 0.0, 0.0], dtype="f")
    y -= n * n[0]
    if np.linalg.norm(y) < 0.01:
        y = np.array([0.0, 1.0, 0.0], dtype="f") - n * n[1]
    y /= np.linalg.norm(y)
    return np.stack([n, y, np.cross(y, n)]), float(values[-1] / max(0.001, values[-2]))


@lru_cache(maxsize=1)
def _grid():
    z = np.arange(-79, 80, 2, dtype="f")
    x = np.arange(-75, 76, 2, dtype="f")
    return np.stack(np.meshgrid(z, x, x, indexing="ij"), axis=-1)


def directional_score(cube, frame):
    """Positive suggests +frame[0], negative suggests -frame[0]. No calibration."""
    check(cube)
    nodes = _grid()
    coord = (nodes.reshape(-1, 3) @ frame + 128).T.reshape((3,) + nodes.shape[:-1])
    # A few oblique corners can leave the array. Reflect only within this cube.
    raw = map_coordinates(cube, coord, order=1, mode="reflect", output="f", prefilter=False)
    u = gaussian_filter(raw, (0.6, 1.0, 1.0))
    gy, gx = np.gradient(u, axis=(1, 2))
    power = gy**2 + gx**2
    contrast = (gy**2 - gx**2) / (power + 12.0)
    energy = np.sqrt(power + 2.0)
    mid = np.s_[1:-1, 2:-2, 2:-2]
    back = np.s_[:-2, 2:-2, 2:-2]
    front = np.s_[2:, 2:-2, 2:-2]
    valid = (u[mid] > 3) & (u[back] > 3) & (u[front] > 3)
    # Odd in depth, even in either tangent orientation.
    difference = np.clip(energy[front] - energy[back], -8.0, 8.0)
    return float(np.sum(contrast[mid] * difference * valid, dtype="d") / max(1, valid.sum()))
