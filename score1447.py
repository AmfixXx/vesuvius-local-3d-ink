"""Optional evaluation on the released PHerc1447 annotations after inference.

Reads only a completed output Zarr and the released annotation package.
The volume driver has no dependency on this module or on any labels.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import minimum_filter
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import tifffile
import zarr


def sample(root, winding):
    p = root / winding
    meta = json.loads((p / "tifxyz/meta.json").read_bytes())
    if meta["scale"] != [0.25, 0.25] or meta["uuid"] != "PHerc1447_" + winding:
        raise ValueError("Check the winding and mesh scale")

    def channel(name):
        with Image.open(p / "labels" / (name + ".png")) as im:
            return np.asarray(im.convert("L"))[::4, ::4].copy()

    mask = channel("mask") > 0
    label = channel("inklabels") > 127
    grid = np.stack([tifffile.imread(p / "tifxyz" / (axis + ".tif")) for axis in "zyx"], -1)
    if grid.shape[:2] != mask.shape or label.shape != mask.shape:
        raise ValueError("Mesh and labels have different dimensions")
    valid = minimum_filter((grid > 0).all(-1), size=3, mode="nearest")
    area = np.linalg.norm(np.cross(np.gradient(grid, axis=0), np.gradient(grid, axis=1)), axis=2)
    ok = valid & (area > 4) & (area < 48) & mask
    if winding == "w058":
        ok &= 4 * np.arange(ok.shape[1])[None] >= 2734
    pos = np.rint(grid[ok].astype(np.float32)).astype(np.int64)
    expected = {"w058": 95498, "w060": 201925}[winding]
    if len(pos) != expected or pos[:, 0].max() + 256 >= 16198:
        raise ValueError("Recheck the pinned annotations and Z limits")
    return pos, label[ok]


def measure(truth, score):
    if not np.isfinite(score).all() or score.min() < 0 or score.max() > 1.00001:
        raise ValueError("Out-of-range or nonfinite scores")
    if len(np.unique(truth)) != 2:
        raise ValueError("Both classes are needed")
    f, t, _ = roc_curve(truth, score)
    return dict(
        n=len(truth),
        prevalence=float(truth.mean()),
        auc=float(roc_auc_score(truth, score)),
        ap=float(average_precision_score(truth, score)),
        fpr80=float(f[t >= 0.8][0]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="ZYX output of volume.py for PHerc1447")
    parser.add_argument(
        "annotation_root", type=Path, help="Directory containing w058/ and/or w060/"
    )
    parser.add_argument("winding", choices=["w058", "w060"])
    parser.add_argument("--partial", action="store_true", help="Only for a smaller sanity check")
    args = parser.parse_args()
    a = zarr.open_array(args.predictions, mode="r")
    if not a.attrs["complete"] or a.shape != (24297, 8343, 8343):
        raise ValueError("Expected complete predictions for the PHerc1447 array")
    pos, y = sample(args.annotation_root, args.winding)
    lo, hi = np.asarray(a.attrs["roi_zyx"])
    take = ((pos >= lo) & (pos < hi)).all(axis=1)
    if not take.any() or (not args.partial and not take.all()):
        raise ValueError("ROI does not cover the sample. Choose a larger ROI.")
    coords = tuple(pos[take].T)
    scores = np.asarray(a.vindex[coords], dtype="d") / a.attrs["score_divisor"]
    result = measure(y[take], scores)
    print(
        json.dumps(
            dict(**result, winding=args.winding, available=len(pos), partial=not bool(take.all())),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
