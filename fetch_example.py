"""Fetch only the 78 public CT chunks for the fixed 96^3 smoke test.
The resulting array is incomplete outside that experiment.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import shutil
import tempfile
import time
import urllib.request
from prepare import AXES, ROOT, digest
from tiling import box
from bcc import centres, RADIUS


def manifest():
    entries = json.loads((ROOT / "sample-hashes.json").read_bytes())
    lo, hi = box(AXES["PHerc1447"]["shape_zyx"], (13536, 13632), (2784, 2880, 5280, 5376))
    blocks = set()
    for c in centres(lo, hi, RADIUS):
        for t in itertools.product(*(range((i - 128) // 128, 1 + (i + 127) // 128) for i in c)):
            if (t[0] + 1) * 128 > 16198 or min(t) < 0:
                raise ValueError("Check sample extent")
            blocks.add("/".join(map(str, t)))
    if len(blocks) != 78 or set(entries) != blocks | {".zarray"}:
        raise ValueError("Sample manifest does not cover the planned crops")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="New or resumable directory for this partial CT array only"
    )
    opt = parser.parse_args()
    base = (
        "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/volumes/"
        + AXES["PHerc1447"]["volume"]
        + "/0/"
    )
    files = manifest()
    folder = opt.folder
    if folder.exists() and not (folder / "PARTIAL-SAMPLE.txt").is_file():
        raise FileExistsError("Choose a directory reserved for this partial example")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "PARTIAL-SAMPLE.txt").write_text(
        "PHerc1447. Incomplete source array. Only for the box in README.md.\n" + base + "\n",
        encoding="utf-8",
    )
    if shutil.disk_usage(folder).free < 220000000:
        raise OSError("Please allow room for the example and its output")

    def fetch(k):
        path = folder / "0" / k
        if path.exists():
            if digest(path) != files[k]:
                raise ValueError(f"{path} exists with different content")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            try:
                with urllib.request.urlopen(base + k, timeout=45) as req:
                    data = req.read(128**3 + 1)
                if hashlib.sha256(data).hexdigest() != files[k]:
                    raise ValueError(f"Unexpected data for {k}")
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                    temp = Path(f.name)
                    f.write(data)
                temp.replace(path)
                return
            except OSError:
                if i == 2:
                    raise
                time.sleep(2**i)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, [k for k in files if k != ".zarray"]))
    fetch(".zarray")
    print("78 CT chunks and metadata verified for the README test only.", folder / "0", flush=True)


if __name__ == "__main__":
    main()
