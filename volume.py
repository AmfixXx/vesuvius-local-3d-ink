"""Run the fixed local pipeline on a native 8-9 um Herculaneum Zarr array."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import zarr

from tiling import box
from bcc import RADIUS, CORE, run, workload


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Level-zero ZYX uint8 Zarr array, e.g. volume.zarr/0")
    parser.add_argument(
        "output", help="New directory for a sparse Zarr array in global ZYX coordinates"
    )
    parser.add_argument(
        "--umbilicus",
        required=True,
        type=Path,
        help="JSON control_points with x,y,z in input voxel coordinates",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("reader-v4.pth"),
        help="Pinned Reader v4 checkpoint. Downloaded and verified if absent.",
    )
    parser.add_argument(
        "--z-range",
        nargs=2,
        type=int,
        metavar=("LO", "HI"),
        help="Half-open Z interval. Omit to process the full Z range.",
    )
    parser.add_argument(
        "--yx-range",
        nargs=4,
        type=int,
        metavar=("Y0", "Y1", "X0", "X1"),
        help="Optional half-open transverse interval for a local check",
    )
    parser.add_argument(
        "--float32", action="store_true", help="Store scores in [0,1] without uint16 quantization"
    )
    parser.add_argument(
        "--plan", action="store_true", help="Show tile count and uncompressed maximum. No writes."
    )
    return parser.parse_args()


def read_axis(path):
    raw = json.loads(path.read_text(encoding="utf-8"))["control_points"]
    a = np.asarray([[point[k] for k in ("z", "y", "x")] for point in raw], dtype=np.float64)
    if len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Umbilicus requires at least two finite XYZ points")
    a = a[a[:, 0].argsort()]
    if np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError("Umbilicus Z values must be unique")
    return a


def main():
    args = parse()
    if Path(args.output).resolve().is_relative_to(Path(args.input).resolve()):
        raise ValueError("Store predictions outside the input array")

    volume = zarr.open_array(args.input, mode="r")
    if volume.ndim != 3 or volume.dtype != np.uint8:
        raise ValueError("Provide native level-0 uint8 ZYX rather than a multiscale group")
    lo, hi = box(volume.shape, args.z_range, args.yx_range)
    line = read_axis(args.umbilicus)
    dtype = np.dtype("f4") if args.float32 else np.dtype("u2")
    scale = 1 if args.float32 else 65535
    meta = dict(
        axes="zyx",
        roi_zyx=[lo.tolist(), hi.tolist()],
        complete=False,
        score_divisor=scale,
        lattice="BCC",
        step=96,
        radius=RADIUS,
        core=CORE,
        axis_sha256=hashlib.sha256(args.umbilicus.read_bytes()).hexdigest(),
    )
    # Allocate only the intersected sparse chunks. Report an uncompressed bound
    # for their payloads, excluding file metadata and filesystem block overhead.
    n_chunks = int(np.prod((hi + 95) // 96 - lo // 96))
    print(
        json.dumps(
            dict(
                **meta,
                tiles=workload(lo, hi, RADIUS),
                uncompressed_chunk_bytes=n_chunks * 96**3 * dtype.itemsize,
            )
        ),
        flush=True,
    )
    if args.plan:
        return
    if Path(args.output).exists():
        raise FileExistsError("Choose a new output directory")
    import torch
    import solver

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is needed for inference")
    network = solver.Reference(args.weights)
    out = zarr.open_array(
        args.output,
        mode="w-",
        shape=volume.shape,
        chunks=(96,) * 3,
        dtype=dtype,
        fill_value=0,
        zarr_format=2,
    )
    out.attrs.update(dict(**meta, weights_sha256=solver.SHA))

    def predict(ct, centre):
        return solver.infer_ball(network, ct, solver.toward(centre, line), RADIUS)

    with torch.inference_mode():
        counts = run(volume, out, lo, hi, predict, RADIUS)
    out.attrs.update(dict(counts=counts, complete=True))
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
