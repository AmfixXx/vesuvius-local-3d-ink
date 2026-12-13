# Model and data provenance

## Training declaration

**Training by this submission** — none. There are no training volumes, voxel boxes, teacher predictions or per-scroll fits for the submitted code. No fitting, distillation, pretraining or adaptation on the reserved regions or their physical counterparts was performed for this model. The geometric operations are fixed numerical functions. Development comparisons used existing data and evaluated candidate rules. Diagnostic models and exploratory results outside this package are absent from its inference path.

The one neural component is Domenico Russo's public [Reader v4](https://github.com/DomRusso2/reader-v4). It is one of the explicit community checkpoint examples in the [3D Ink Detection Prize rules](https://scrollprize.org/prizes). Use the [checkpoint](https://huggingface.co/domenicor046/reader-v4/resolve/56c942feb458384fc0c7848934f67f3c6d393aaf/reader-v4.pth) from [this release](https://huggingface.co/domenicor046/reader-v4/tree/56c942feb458384fc0c7848934f67f3c6d393aaf).

| Property | Value |
|---|---|
| Size | 138,383,307 bytes |
| SHA-256 | `d3bf96b910916d0a9653aaaf11d6033cbc17b3db32c0130a56084917fab8fecb` |
| License | MIT, see [the original notice](READER-LICENSE) |
| Use here | Frozen inference in `solver.py`, verified before deserialization |

The [author's model card](https://huggingface.co/domenicor046/reader-v4/blob/56c942feb458384fc0c7848934f67f3c6d393aaf/README.md) describes the training schedule and transformation from the [Reader v3](https://github.com/DomRusso2/reader-v3) corpus. Its upstream label source is [Reader v2 labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels/tree/112fe71eb71bcd382a793f61bb53ab4b18313b47). The [70-row manifest](https://huggingface.co/datasets/domenicor046/reader-v2-labels/blob/112fe71eb71bcd382a793f61bb53ab4b18313b47/manifest.csv) identifies each surface by object, segment, ZYX canvas, label plane and bucket paths. Its SHA-256 is `18e1604ea5aacc1fe1b4694176375e919b06540763a19e701fc5c31dffaaf9f3`.

| Upstream object | Surfaces |
|---|---:|
| PHerc0139 | 20 |
| PHerc0500P2 | 18 |
| PHerc0009B | 14 |
| PHerc0814 | 8 |
| PHerc0343P | 6 |
| PHerc0172 | 4 |

None of PHerc1447, PHerc0846B or PHerc0211 is named in that manifest. These counts describe the upstream source corpus. I did not reconstruct or audit each upstream optimizer step. Reproduction starts from the explicitly allowed pinned weights. No training script is needed to reproduce this submission.

## External input at inference

The only external spatial information is the permitted umbilicus. The [13 records](axes.json) specify an exact scan, dimensions, sampling pitch, source URL, digest, credit and license. Each was selected by the same rule from [Chase Hendrick's centre lines, version 2.9](https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines/tree/99ea1e2bba1c3d53e36406e038a1378d9f19d1e3). Use the unique non-superseded `finder-v2` entry for the designated volume, including a trimmed revision if the index points to it. This supplies XYZ control points. The model consumes neither the axis estimator nor any of its internal maps. The same interpolation and orientation rule apply everywhere. The centre lines retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

The inventory is for retrieval and validation. The solver receives the transverse vector with no scroll identifier. A valid umbilicus in the same frame can be supplied for an additional scan.

## Scans and validation inputs

- Giorgio Angelotti, Stephen Parsons, Sean Johnson and colleagues, [Vesuvius Challenge — CT Scans of Herculaneum Papyri](https://scrollprize.org/data#how-to-cite), Vesuvius Challenge. [Data browser](https://scrollprize.org/data_browser) and [licensing](https://scrollprize.org/data#licenses). The native CT sources are subject to [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) unless specified otherwise. This code resamples local crops and computes derived scores. Raw volumes are not distributed here.
- [PHerc1447](https://scrollprize.org/data_browser/PHerc1447), scan 20250521151220, 8.640 µm. [Metadata of the exact example array](https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/.zarray). The example downloads unmodified chunks within Z 13,312–13,823. The reserved interval begins at 16,198.
- [Youssef Nader's PHerc1447 surfaces and annotations](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317), w058 and w060, evaluation only. The optional scorer reads geometry and two released PNGs after inference.
- [PHerc0846B](https://scrollprize.org/data_browser/PHerc0846B), scan 20250804142305, 9.362 µm. The reference is [B. Koenders' published geometry and Reader v3 map](https://github.com/brkzak/Pherc0846B_submission), Git tree `daabe53b90654f9aa46e1512bf4bef251fd3975b`. This object is outside the 13 designated volumes.
- [PHerc0211](https://scrollprize.org/data_browser/PHerc0211), scan 20250821151803, 9.362 µm. The published segment is `20261028201525-crop1711-lines123-v9`. The [earlier reading](https://scrollprize.substack.com/p/first-letters-emerge-from-pherc-211) is by Priyank Aranke. The diagnostic only uses CT blocks at Z 7,296–9,599, below 12,944.

The [MIT license](LICENSE) covers the original code. It does not relicense any external scan, weight file, annotation, mesh or centre line. Observe each resource's terms before use.