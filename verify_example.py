"""Cross-check the single-crop API against the saved PHerc1447 example volume."""

import argparse
import hashlib
import itertools
from pathlib import Path

import numpy as np
import zarr

from solver import Reference, SHA, predict_crop, toward
from volume import read_axis

LOW = np.array([13536, 2784, 5280])
HIGH = LOW + 96


def example_centres():
    # For a grid-aligned 96-cube, the first phase contributes the eight corners.
    # In the shifted phase only the central cube and face/edge neighbours reach it.
    for d in itertools.product([0, 96], repeat=3):
        yield LOW + d
    for d in itertools.product([-96, 0, 96], repeat=3):
        if 0 in d:
            yield LOW + 48 + d


def rect(start, end):
    return tuple(slice(i, j) for i, j in zip(start, end))


def verify(source, produced, axis, checkpoint):
    ref = zarr.open_array(produced, mode="r")
    ct = zarr.open_array(source, mode="r")
    a = ref.attrs
    if not (
        a["complete"]
        and a["roi_zyx"] == [LOW.tolist(), HIGH.tolist()]
        and a["axis_sha256"] == hashlib.sha256(axis.read_bytes()).hexdigest()
        and a["weights_sha256"] == SHA
        and a["counts"]["tiles"] == 27
        and a["core"] == 54
        and ref.shape == ct.shape
    ):
        raise ValueError("Expected the completed example from the README")
    axis = read_axis(axis)
    network = Reference(checkpoint)
    total = np.zeros((96,) * 3, dtype=np.float64)
    weight_sum = np.zeros_like(total)
    support = np.zeros_like(total, dtype=np.int16)
    for c in example_centres():
        raw = ct[rect(c - 128, c + 128)]
        score, weight = predict_crop(network, raw, toward(c, axis))
        if not (
            score.shape == weight.shape == (256,) * 3
            and np.isfinite(score).all()
            and score.min() >= 0
            and score.max() <= 1
            and np.isfinite(weight).all()
            and weight.min() >= 0
            and weight.max() <= 1
        ):
            raise ArithmeticError("Invalid single-crop result")
        start = np.maximum(LOW, c - 128)
        end = np.minimum(HIGH, c + 128)
        src = rect(start - c + 128, end - c + 128)
        dst = rect(start - LOW, end - LOW)
        total[dst] += score[src].astype(np.float64) * weight[src]
        weight_sum[dst] += weight[src]
        support[dst] += weight[src] > 0

    observed = ref[rect(LOW, HIGH)].astype(np.float64) / a["score_divisor"]
    err = np.abs(observed - total)
    unity_err = np.abs(weight_sum - 1.0).max()
    # Allow accumulation error and small CUDA variation in addition to
    # the maximum rounding error for one stored contribution at a time.
    tolerance = 2.0e-5
    if ref.dtype == np.uint16:
        tolerance = tolerance + 0.5 * support.astype("d") / 65535.0
    print("positions", total.size, "overlap range", int(support.min()), int(support.max()))
    print("max weight-sum error", float(unity_err))
    print("mean absolute error", float(err.mean()), "maximum", float(err.max()))
    if (
        unity_err > 1e-6
        or np.ptp(total) < 0.1
        or not np.isfinite(err).all()
        or np.any(err > tolerance)
    ):
        raise ArithmeticError("Mismatch between crop and volume results")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("input")
    args.add_argument("output")
    args.add_argument("--umbilicus", type=Path, default=Path("inputs/PHerc1447.json"))
    args.add_argument("--weights", type=Path, default=Path("inputs/reader-v4.pth"))
    opt = args.parse_args()
    verify(opt.input, opt.output, opt.umbilicus, opt.weights)
