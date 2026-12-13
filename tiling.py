"""Fixed spatial partition of unity and crop-local inference driver.

All coordinates are integer Z,Y,X voxel centres. Input touches only one crop
at a time. Every emitted tile has a position-dependent but data-independent
weight. Only the weighted sum is stored in the output Zarr array.
"""

import numpy as np


WIDTH = 96


def box(shape, z_range=None, yx_range=None):
    if len(shape) != 3 or np.min(shape) <= 0:
        raise ValueError("An input with three nonempty axes is required")
    lo, hi = np.zeros(3, dtype=np.int64), np.array(shape, dtype=np.int64)
    if z_range is not None:
        lo[0], hi[0] = z_range
    if yx_range is not None:
        lo[1], hi[1], lo[2], hi[2] = yx_range
    if (lo < 0).any() or (hi > shape).any() or (hi <= lo).any():
        raise ValueError("Use a nonempty in-bounds ROI with exclusive upper limits")
    return lo, hi


def slices(lo, hi):
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def cube(reader, centre):
    """Read exactly 256^3 voxels, treating out-of-array coordinates as zero."""
    lo = np.asarray(centre) - 128
    hi = lo + 256
    start, stop = np.maximum(lo, 0), np.minimum(hi, reader.shape)
    if (start >= stop).any():
        raise ValueError("No input support")
    data = reader[slices(start, stop)]
    if data.dtype != np.uint8 or tuple(data.shape) != tuple(stop - start):
        raise ValueError("Check input type, axis order and shape")
    if np.array_equal(start, lo) and np.array_equal(stop, hi):
        return np.ascontiguousarray(data)
    result = np.zeros((256,) * 3, np.uint8)
    result[slices(start - lo, stop - lo)] = data
    return result


def sign_rule(cosine, texture):
    """The high-alignment branch does not need the texture score."""
    value = cosine if abs(cosine) >= 0.65 or texture == 0 else texture
    return 1 if value >= 0 else -1


def choose_frame(ct, radial):
    import facing

    r, _ = facing.basis(ct)
    norm = np.linalg.norm(radial)
    cos = float(radial @ r[0]) / max(1.0e-8, float(norm))
    score = 0.0 if abs(cos) >= 0.65 else facing.directional_score(ct, r)
    if sign_rule(cos, score) < 0:
        r[[0, 2]] *= -1
    return r
