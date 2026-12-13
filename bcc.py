"""Body-centred cubic output lattice with fixed radial overlap weights.

All centres and array indices are expressed in global, zero-based ZYX.
The origin and phase of the lattice never depend on the requested ROI.
"""

import itertools
import time
from collections import OrderedDict
from functools import lru_cache

import numpy as np

from tiling import WIDTH, cube, slices

RADIUS = 80
CORE = 54


def axes(lo, hi, phase, radius):
    """Centres whose enclosing boxes meet the ROI."""
    return tuple(
        range(int((a - radius - phase) // WIDTH + 1) * WIDTH + phase, int(b + radius - 1), WIDTH)
        for a, b in zip(lo, hi)
    )


def centres(lo, hi, radius):
    # Interleave the sublattices in z, with each plane still ordered by y then x.
    directions = [
        (z, y, x)
        for phase in (0, WIDTH // 2)
        for zz, y, x in (axes(lo, hi, phase, radius),)
        for z in zz
    ]
    for z, rows, cols in sorted(directions):
        for y, x in itertools.product(rows, cols):
            c = np.array([z, y, x], dtype=np.int64)
            delta = c - np.clip(c, lo, hi - 1)
            if delta @ delta < radius**2:
                yield c


def workload(lo, hi, radius):
    """Count centres analytically by distances to each side of the box."""
    count = 0
    for phase in (0, WIDTH // 2):
        loc = axes(lo, hi, phase, radius)
        per_axis = []
        for a, b, t in zip(lo, hi, loc):
            u = np.asarray(t)
            d = u - np.clip(u, a, b - 1)
            per_axis.append(list(zip(*np.unique(d * d, return_counts=True))))
        for x, y, z in itertools.product(*per_axis):
            if x[0] + y[0] + z[0] < radius**2:
                count += int(x[1]) * int(y[1]) * int(z[1])
    return count


@lru_cache(maxsize=2)
def weights(radius):
    """Normalize on one period, including centres outside the requested box.

    The sum is unchanged under a shift by (48,48,48). Thus both phases use
    the same stencil. For radius 64 the geometric sampling guarantee is
    24*sqrt(5) < 64. Zero-weight faces at +/-radius are omitted.
    """
    if radius not in (64, 80):
        raise ValueError("Expected radius 64 or 80")
    t = np.arange(1 - radius, radius, dtype=np.int32)
    q = t * t
    sq = q[:, None, None] + q[None, :, None] + q[None, None, :]
    # The BCC covering radius is less than 54. Keep full raw weight
    # to this distance and taper smoothly before the open support boundary.
    distance = np.sqrt(sq.astype("d"))
    fraction = np.clip((distance - CORE) / (radius - CORE), 0.0, 1.0)
    w = 0.5 + 0.5 * np.cos(np.pi * fraction)
    w[sq >= radius**2] = 0.0
    ix = t % WIDTH
    flat = (ix[:, None, None] * WIDTH + ix[None, :, None]) * WIDTH + ix[None, None, :]
    first = np.bincount(flat.ravel(), weights=w.ravel(), minlength=WIDTH**3)
    period = first.reshape((WIDTH,) * 3)
    denom = period + np.roll(period, (WIDTH // 2,) * 3, axis=(0, 1, 2))
    if not (denom > 0).all():
        raise ArithmeticError("Uncovered lattice site")
    w /= denom.ravel()[flat]
    result = w.astype(np.float32)
    result.setflags(write=False)
    return result


class Accumulator:
    """A bounded cache of output chunks. No score feeds back into inference."""

    def __init__(self, output, capacity=26):
        if capacity < 1:
            raise ValueError("Cache must hold at least one chunk")
        self.output = output
        self.quant = output.dtype == np.uint16
        self.capacity = capacity
        self.cache = OrderedDict()

    def flush_one(self):
        _, (where, a) = self.cache.popitem(last=False)
        self.output[where] = a

    def finish(self):
        while self.cache:
            self.flush_one()

    def chunk(self, key, start):
        if key not in self.cache:
            if len(self.cache) >= self.capacity:
                self.flush_one()
            where = slices(start, np.minimum(start + WIDTH, self.output.shape))
            self.cache[key] = where, self.output[where]
        self.cache.move_to_end(key)
        return self.cache[key][1]

    def add(self, c, data, w, lo, hi):
        radius = (w.shape[0] + 1) // 2
        origin = c - radius + 1
        left = np.maximum(lo, origin)
        right = np.minimum(hi, c + radius)
        ranges = [range(int(a // WIDTH), int((b - 1) // WIDTH) + 1) for a, b in zip(left, right)]
        for key in itertools.product(*ranges):
            start = np.asarray(key) * WIDTH
            a = np.maximum(left, start)
            b = np.minimum(right, start + WIDTH)
            delta = c - np.clip(c, a, b - 1)
            if delta @ delta >= radius**2:
                continue
            dst = slices(a - start, b - start)
            src = slices(a - origin, b - origin)
            part = w[src] * data[src]
            chunk = self.chunk(key, start)
            if self.quant:
                # Per-addition rounding with saturation, error <= N/2 levels.
                values = np.rint(part.astype("d") * 65535.0) + chunk[dst]
                chunk[dst] = values.clip(0, 65535).astype(np.uint16)
            else:
                chunk[dst] += part


def run(reader, output, lo, hi, predict, radius, log_interval=100, cache=26):
    """Predict on each full native input cube; write the fixed weighted ROI."""
    if reader.dtype != np.uint8 or reader.shape != output.shape:
        raise ValueError("Expected same shape and uint8 input")
    if output.dtype not in (np.float32, np.uint16):
        raise ValueError("Float or uint16 output needed")
    started = time.monotonic()
    w = weights(radius)
    acc = Accumulator(output, cache)
    total = workload(lo, hi, radius)
    counts = {"tiles": 0, "empty": 0, "inferred": 0}
    for centre in centres(lo, hi, radius):
        counts["tiles"] += 1
        ct = cube(reader, centre)
        if not ct.any():
            counts["empty"] += 1
        else:
            scores = predict(ct, centre)
            if (
                scores.shape != w.shape
                or not np.isfinite(scores).all()
                or scores.min() < 0
                or scores.max() > 1
            ):
                raise ValueError("Invalid scores")
            acc.add(centre, scores, w, lo, hi)
            counts["inferred"] += 1
        if log_interval and (counts["tiles"] % log_interval == 0 or counts["tiles"] == total):
            print(
                "tile",
                counts["tiles"],
                "of",
                total,
                "skipped",
                counts["empty"],
                "wall seconds",
                round(time.monotonic() - started, 1),
                flush=True,
            )
    acc.finish()
    if counts["tiles"] != total:
        raise ArithmeticError("Unexpected centre count")
    counts["wall_seconds"] = round(time.monotonic() - started, 2)
    return counts
