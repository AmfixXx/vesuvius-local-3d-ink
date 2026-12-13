# Validation on native CT

## Scope

All scores come from single-crop CT predictions and fixed spatial weights. The only other model input is a vector toward the umbilicus. Surface geometry specifies **where to measure** a finished prediction. It is never passed to the predictor, its preprocessing or the blending function.

For the large comparisons I evaluated the mathematical field sparsely. I enumerated all input centres with nonzero weight at a requested voxel, ran each complete crop, and queried the resulting local score field only at the requested output positions. This saves output storage. I also ran dense Zarr boxes to check the equivalence. There was no whole-scroll inference run. These are development results. They cannot establish prize eligibility or the number of readable letters on unseen scans.

## PHerc1447, two labelled sites

Youssef Nader's released masks and winding meshes are used for scoring only. The sample is restricted to every fourth position on each image axis, at grid nodes where the winding is labelled, a 3 × 3 neighbourhood has positive coordinates, and the magnitude of the cross product of grid derivatives is between 4 and 48 square voxels. I sample at the nearest integer ZYX location. I used the right-hand part of w058 from label column 2734 onward and the full eligible region of w060. The thresholds and positions are implemented in [score1447.py](score1447.py).

| Site | Positions | Ink | Input crops | ROC AUC | Average precision | FPR at 80% recall |
|---|---:|---:|---:|---:|---:|---:|
| w058 | 95,498 | 23,948 | 720 | 0.7927 | 0.6012 | 0.3730 |
| w060 | 201,925 | 52,592 | 1,486 | 0.7428 | 0.5515 | 0.4750 |

FPR is the first false-positive rate on the empirical ROC curve at or above the specified recall. The two sites are on the same scroll. They contain many correlated samples. The geometric rules were developed using measurements on public data, including these views. No weights were trained. The w058 and w060 regions are absent from the upstream Reader manifest. A good AUC at a known sheet is weaker evidence than a readable line and does not measure discrimination against adjacent sheets.

### How to repeat the labelled comparison

Use the dependency versions in [requirements-eval.txt](requirements-eval.txt) and prepare the weights and umbilicus as in the [README](README.md). For an inexpensive check, use the README example output. The annotation download is separate from the CT and inference programs.

```sh
python -m pip install -r requirements-eval.txt
python fetch_annotations.py w058
python score1447.py right.zarr inputs/labels w058 --partial
```

The example contains only 728 of the positions, including 38 positives. The partial flag is deliberately required. Do not compare this small subset to the table above.

To reproduce the two full rows, supply a locally complete PHerc1447 array including the surrounding crop halo. The following reference procedure computes a dense bounding box, which takes substantially more compute than querying the local field sparsely. All upper limits are exclusive. Plan output storage and use the planner before scheduling a run.

```sh
python fetch_annotations.py both
python volume.py /data/PHerc1447.zarr/0 a.zarr --weights inputs/reader-v4.pth --umbilicus inputs/PHerc1447.json --z-range 13105 14485 --yx-range 2199 2994 3779 5436 --float32
python score1447.py a.zarr inputs/labels w058
python volume.py /data/PHerc1447.zarr/0 b.zarr --weights inputs/reader-v4.pth --umbilicus inputs/PHerc1447.json --z-range 11103 14096 --yx-range 2241 3279 2540 5102 --float32
python score1447.py b.zarr inputs/labels w060
```

The input halos for the sparse evaluation fall in native Z intervals [12928, 14672) and [10912, 14288). Neither approaches the reserved interval starting at 16198. Annotations, derived scores and scans are not distributed with this code. See [sources and licenses](SOURCES.md).

## Spatial mixing and continuity

The submitted choice is the BCC lattice with a plateau up to 54 voxels followed by a cosine taper to 80. The plateau follows the covering radius rounded up. This was an exploratory refinement after comparing fully tapered, uniform and nearest-centre weighting. All four variants below reuse the same local predictions. The nearest-centre control averages exact ties.

| Site | Weights | ROC AUC | AP | FPR80 | Change at a nearest-centre switch |
|---|---|---:|---:|---:|---:|
| w058 | Nearest | 0.7796 | 0.5822 | 0.4015 | 3.217 |
| w058 | Cosine over the full radius | 0.7899 | 0.5959 | 0.3768 | 0.972 |
| w058 | Uniform to 80 | 0.7926 | 0.6008 | 0.3755 | 0.931 |
| w058 | **Plateau and taper** | **0.7927** | **0.6012** | **0.3730** | **0.946** |
| w060 | Nearest | 0.7320 | 0.5360 | 0.5031 | 3.190 |
| w060 | Cosine over the full radius | 0.7402 | 0.5470 | 0.4799 | 0.970 |
| w060 | Uniform to 80 | 0.7446 | 0.5539 | 0.4684 | 0.955 |
| w060 | **Plateau and taper** | **0.7428** | **0.5515** | **0.4750** | **0.974** |

The last column compares the mean absolute change across a change of nearest centre to the mean within one centre. I used horizontal and vertical neighbours with equal ground-truth class and separation in [3.76, 4.24) native voxels. A second check groups edges by any change in the set of overlapping balls. For the submitted weights, these ratios are 1.036 and 1.032. Uniform weighting gives a slightly better w060 score, but changes discontinuously at the support edge. With the smooth taper the fraction of unnormalised weight whose warped depth lies outside the last evaluated centre is 0.00177% and 0.00523% respectively.

For an exploratory paired sensitivity check I resampled whole blocks of 58 × 58 grid sites (about 2 mm) with replacement. I used the same 600 sets of block multiplicities for each method, 40 and 95 occupied blocks, and 2,048 score bins. The central 95% of AP differences against a full cosine spanned +0.0006 to +0.0095 and +0.0009 to +0.0086. The corresponding FPR differences include zero. These ranges reflect subsampling within two chosen areas, with no adjustment for method selection.

## PHerc0846B, agreement with a prior prediction

The published Reader v3 map by B. Koenders is a separate check on already read material. The two networks share development data. The reference is a prediction, so this test does not provide true positive rates. I sampled every fourth pixel of the published chart using the half-pixel convention, in rows 2400–4511 and 544–2399, columns 2280–4391. Only valid, supported positions enter the comparison.

| Field | Paired positions | Pearson correlation | Spearman correlation | Overlap of highest deciles | Largest translated Pearson correlation |
|---|---:|---:|---:|---:|---:|
| Central | 278,784 | 0.7891 | 0.7159 | 68.2% | 0.1703 |
| Upper | 221,106 | 0.7612 | 0.6912 | 63.5% | 0.1622 |

The control translates one map by 1, 2, 3 or 4 mm along either axis in both directions. The original full cosine gave 0.7800 and 0.7545. The improved agreement still leaves visibly interrupted strokes. Assessing continuous text requires review of actual outputs.

## Compute and support

The planner counted 14,468,021 intersecting crop centres over the upper thirds of all 13 named evaluation volumes before skipping zeros. Their uncompressed uint16 score payload would be about 12.07 TB before chunk padding. A production run should use bounded ranges and multiple machines. Sparse local tests are not a benchmark of full-scroll throughput. Empty tiles are skipped, with their contribution defined as zero.

Run `python -m unittest discover -s . -v` for CPU checks of lattice geometry, normalization, crop boundaries, independent work planning, the input inventory, and axis handling. The real-data `verify_example.py` check enumerates the 27 contributing centres independently of the volume driver, calls the single-crop API, and checks all 884,736 output positions.
