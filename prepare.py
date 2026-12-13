"""Download fixed umbilici and optionally the Reader v4 checkpoint. No CT or labels."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
AXES = json.loads((ROOT / "axes.json").read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def acquire_axis(name, folder):
    item = AXES[name]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (name + ".json")
    if target.exists():
        if digest(target) != item["sha256"]:
            raise ValueError(f"{target} exists with different content")
    else:
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as handle:
            tmp = Path(handle.name)
        try:
            with urllib.request.urlopen(item["url"], timeout=45) as src:
                data = src.read(1048577)
            if len(data) > 1048576 or hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"Unexpected umbilicus from {item['url']}")
            tmp.write_bytes(data)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    from volume import read_axis

    pts = read_axis(target)
    if (pts < 0).any() or (pts >= item["shape_zyx"]).any():
        raise ValueError("Axis outside the stated volume")
    meta = json.loads(target.read_bytes())["metadata"]
    if meta["source_volume"] != name + "/volumes/" + item["volume"]:
        raise ValueError("Mismatched scan identifier")
    print(name, item["scan"], len(pts), "points", digest(target), target, flush=True)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--axis", nargs="+", choices=sorted(AXES), help="One or more PHerc identifiers"
    )
    parser.add_argument(
        "--all-axes", action="store_true", help="Fetch the 13 umbilici in axes.json"
    )
    parser.add_argument(
        "--weights", action="store_true", help="Fetch and verify Reader v4 (138,383,307 bytes)"
    )
    parser.add_argument("--output", type=Path, default=Path("inputs"))
    args = parser.parse_args()
    if not (args.axis or args.all_axes or args.weights):
        parser.error("Choose --axis, --all-axes or --weights")
    for name in sorted(AXES) if args.all_axes else args.axis or []:
        acquire_axis(name, args.output)
    if args.weights:
        from solver import check_weights

        p = check_weights(args.output / "reader-v4.pth")
        print("reader-v4", digest(p), p, flush=True)


if __name__ == "__main__":
    main()
