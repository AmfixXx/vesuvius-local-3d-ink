"""Optional evaluation only. Fetch Youssef Nader's released PHerc1447 annotations."""

import argparse
import hashlib
from pathlib import Path
import tempfile
import urllib.request
from prepare import digest

BASE = "https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/7e4d918712a8d8642a6fdeee45b80217c1e98317/"
DIGESTS = {
    "w058/labels/inklabels.png": "ba15dd60fc24d249d2ba6f036f902d340df8c035221d648214e6bb426004b18b",
    "w058/labels/mask.png": "7f8d7e72acc4b3019a1a787e4dba00da6cf72dea3b01be255068780faf622ddd",
    "w058/tifxyz/meta.json": "716dbcb2fd1290a009c402ef68a79dd1680f8843db20a1f425cff205be4dcb42",
    "w058/tifxyz/x.tif": "a1e898eb244421841fd9488d99eb184648935d4f2cf8cd77d55213141ef8afda",
    "w058/tifxyz/y.tif": "78ab2493045ff28009251a20c973024e07b8e46cc82992e1bf89f2dd4f25b225",
    "w058/tifxyz/z.tif": "ee0d5f4b834e7b67ad1cb471113a47dd8ce85c1ea2a251d3ec23ce5185033766",
    "w060/labels/inklabels.png": "a8a4992895de72cb32d6dc33e42969ac77e34cc90354d7800eaaae25cb0778cb",
    "w060/labels/mask.png": "56752a81c88560cdac1321f004ddf95bd6c89f2713aab9eeb0f5dedd07d690bf",
    "w060/tifxyz/meta.json": "5f7a640ac74811ad32404586ce751c9cf6ab19a3cb6e78c14d180c2dad3fac61",
    "w060/tifxyz/x.tif": "eb60515c235a9e4896cf9e18a1493ecc7b1f731f6c38335449383fa4103eb5b8",
    "w060/tifxyz/y.tif": "6040ae248e76cc51b48ad2d8168091235fcd5c68ce692670c0d833663b089f38",
    "w060/tifxyz/z.tif": "e726cb5cd606b96a44a731fcf334732e42aad19e0b5eb365ce9573cf1042e4c9",
}


def fetch_annotations(root, winding):
    for name, expected in DIGESTS.items():
        if not name.startswith(winding + "/"):
            continue
        dest = root / name
        if dest.exists():
            if digest(dest) != expected:
                raise ValueError(f"{dest} already exists with different content")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BASE + name, timeout=60) as http:
            data = http.read(10_000_001)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Mismatched annotation " + name)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
        try:
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    print("Verified", winding, "in", root)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("winding", choices=["w058", "w060", "both"])
    cmd.add_argument("--output", type=Path, default=Path("inputs/labels"))
    args = cmd.parse_args()
    for winding in ("w058", "w060") if args.winding == "both" else [args.winding]:
        fetch_annotations(args.output, winding)
