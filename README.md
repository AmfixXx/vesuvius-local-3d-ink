# Local 3D ink prediction on Herculaneum CT

**Vesuvius Challenge · 3D Ink Detection Prize · Szymon Turkiewicz**

Each prediction starts with one 256 × 256 × 256 crop of native CT and a vector toward the scroll axis. I estimate the local orientation, integrate changes in sheet slope, evaluate a frozen Reader v4 on overlapping depth windows, and map each score back to native 3D coordinates. Two staggered grids of crop centres produce a continuous score volume through a fixed weighted sum. Contributions keep full weight to a radius of 54 voxels and taper to zero at 80.

This is an individual, AI-assisted submission. The contribution is the local geometric and volumetric inference pipeline. Domenico Russo trained the [Reader v4 model](https://github.com/DomRusso2/reader-v4). This project fits no weights. It uses no precomputed surface, mesh, segmentation, label or neighbouring image as input. All evaluation scrolls use one configuration.

[Method](METHOD.md) · [Data, model and licensing](SOURCES.md) · [Tests on real CT](VALIDATION.md)

## Reproduce a small run

Use 64-bit Python 3.12 with a CUDA-capable installation of PyTorch. The development machine used Python 3.12.10, PyTorch 2.11.0+cu128 and an RTX 5060 Ti with 16 GB of VRAM. A local Zarr array with level-zero voxels is required. The CPU planner and unit tests need no CUDA device. On a machine with PyTorch already installed for its GPU, leave that compatible build in place.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s . -v
python prepare.py --axis PHerc1447 --weights
```

The last command downloads one pinned umbilicus and the [pinned 138 MB checkpoint](https://huggingface.co/domenicor046/reader-v4/resolve/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth). Both are verified with SHA-256. Use `python prepare.py --all-axes --weights` to prepare all 13 umbilici. These are small centre-line files. No scan is downloaded.

For a small reproducible test on public data, run `python fetch_example.py inputs/sample`. This downloads the Zarr metadata and exactly 78 CT chunks (about 164 MB) from the Vesuvius Challenge bucket, checked against [sample-hashes.json](sample-hashes.json). Use `inputs/sample/0` as the input in the two commands immediately below. This partial array covers only this test, including all required input halos. [Source and terms](SOURCES.md).

For an existing local scan use [PHerc. 1447](https://scrollprize.org/data_browser/PHerc1447), scan **20250521151220**, 8.640 µm, masked native level zero. If using a complete local scan, replace `inputs/sample/0` below with the path to its three-dimensional uint8 array. Input order is Z, Y, X. The physical array shape is 24,297 × 8,343 × 8,343. Read the original array with its global origin, even for a small output box. Supply every input chunk required by the 256³ crop halo. Missing Zarr chunks resolve to the array fill value, so a partially copied directory can silently omit data.

```sh
python volume.py inputs/sample/0 right.zarr --umbilicus inputs/PHerc1447.json --weights inputs/reader-v4.pth --z-range 13536 13632 --yx-range 2784 2880 5280 5376 --plan
python volume.py inputs/sample/0 right.zarr --umbilicus inputs/PHerc1447.json --weights inputs/reader-v4.pth --z-range 13536 13632 --yx-range 2784 2880 5280 5376
```

To check the single-crop entry point against the compact output above, run `python verify_example.py inputs/sample/0 right.zarr`. This evaluates another 27 crops with an independent enumeration and sums them in double precision. For a check against the published annotations, see [evaluation](VALIDATION.md).

The planner counts 27 intersecting crops. The 96³ output box contains 884,736 scores. A complete run marks `complete` true in the array attributes. The default uint16 scores have divisor 65,535. Append `--float32` for direct floating point storage with divisor 1. This only changes storage. Always use a new output directory.

## Whole volumes and Z ranges

```sh
python volume.py /data/PHerc1545.zarr/0 full.zarr --umbilicus inputs/PHerc1545.json --weights inputs/reader-v4.pth --plan
python volume.py /data/PHerc1545.zarr/0 band.zarr --umbilicus inputs/PHerc1545.json --weights inputs/reader-v4.pth --z-range 8960 9056 --plan
```

Remove `--plan` to run. The first example covers the entire array, the second writes only a 96-slice band. All ranges are zero-based, with an exclusive upper bound. The raw input must cover each intersecting crop. Never crop and recenter the input. The output is a sparse Zarr v2 array in the global frame with 96³ chunks. Unrequested positions have fill value zero. Check `roi_zyx` and `complete` before interpreting a zero as a score.

Use disjoint Z ranges in separate directories for a multi-GPU job. Assign one device per process with `CUDA_VISIBLE_DEVICES`. The lattice is anchored to the global origin, including at a split. Combine each file's requested interior only. Do not have two processes write a single directory. The lower-memory default quantizes each weighted contribution. For numerical comparisons use float32 throughout.

```python
import zarr

a = zarr.open_array("right.zarr", mode="r")
assert a.attrs["complete"]
lo, hi = a.attrs["roi_zyx"]
block = a[tuple(slice(l, h) for l, h in zip(lo, hi))]
scores = block.astype("float32") / a.attrs["score_divisor"]
print(block.shape, scores.min(), scores.max())
```

Only load an entire requested box this way for small tests. For production, plan first and read in slabs. Large runs require substantial disk space and compute. The method is designed to give the same answer when querying a small region of the full volume.

## One crop

```python
import numpy as np
from solver import Reference, predict_crop, toward
from volume import read_axis
from pathlib import Path
from tiling import cube
import zarr

ct = zarr.open_array("inputs/sample/0", mode="r")
center = np.array([13584, 2832, 5328])
axis = read_axis(Path("inputs/PHerc1447.json"))
model = Reference("inputs/reader-v4.pth")
score, weight = predict_crop(model, cube(ct, center), toward(center, axis))
```

Both arrays have shape 256³. Positive weights identify the valid output support. For each native voxel, sum score times weight over all intersecting crops. The volume driver computes this sum using compact stencils. For rendering I suggest starting with the score on the recto or averaging within a thin slab of ±3 native voxels. Avoid projecting through multiple windings.

## Scope of the evidence

On two labelled regions of PHerc. 1447, the native field reaches ROC AUC 0.793 and 0.743. The surface annotations are used only to sample the output for evaluation. Agreement with a published prediction on a different scroll is a separate check. I make no claim of ten consecutive legible letters on five reserved regions. The prize team's evaluation is needed for that conclusion.
