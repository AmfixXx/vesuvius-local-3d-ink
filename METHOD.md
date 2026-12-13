# Method

## What the model predicts

The input is one native CT crop of 256³ uint8 voxels and the vector from the centre of its middle slice toward the supplied umbilicus on that slice. The vector contains no image information. The largest sampling pitch among the 13 listed scans is 9.362 µm, giving a side length of 2.396672 mm. The output is a scalar score per native position within an open ball of radius 80 about the centre. The single-crop interface returns this in a 256³ array with a corresponding weight mask. Any position outside the ball has zero weight. No state dependent on a crop is shared with the next prediction.

## Constructing a local frame

1. Average 2³ blocks in the central 128³ cube. Smooth this reduced image with a Gaussian of standard deviation 1.6. Use the leading eigenvector of a Gaussian-weighted structure tensor as the unsigned sheet normal. The weight standard deviation is 14 on the reduced grid.
2. Project the Z axis into the tangent plane. If the projection is nearly singular, project the Y axis instead. Complete the frame by a cross product. Convert all coordinates using the ZYX convention in the code.
3. When the absolute cosine between normal and centre-line vector reaches 0.65, choose the inward normal. Otherwise estimate the depth order of fibre textures locally. The statistic multiplies tangential gradient anisotropy by the odd depth difference of gradient energy. Reversing the normal reverses its sign. The statistic can be weak or wrong in folded and compressed material. A tie falls back to the radial vote. Reversing the normal also reverses the second tangent.
4. Sample the oriented image with trilinear interpolation. Points beyond the measured input cube reflect within that same array. There is no request for an extra CT voxel outside the crop. Array edges are zero padded before the local model runs.

## Following curvature

The oriented stack spans depths −92 to +92. A preliminary reslice is used to infer changes of slope. From a 4× coarser scale, estimate lateral slopes using smoothed local products of normal and tangent gradients. Limit each component to ±0.65 to avoid extrapolating near perpendicular sheets. Integrate the resulting field by solving a quadratic least squares problem. In coarse voxel units it minimizes

$$
\lVert D_y h - g_y\rVert^2 +
\lVert D_x h - g_x\rVert^2 +
1.5\lVert D_z h\rVert^2 + 0.002\lVert h\rVert^2 .
$$

Here each finite difference uses an adjacent pair. The slope target on an edge is the mean of the two nodal estimates. The normal equations are diagonal in a separable cosine basis with Neumann boundaries. Scale the solution by 4 × 0.85 and clip it to ±20 native voxels. For each desired depth $q$, solve $z=q+h(z,y,x)$ by four fixed-point updates starting with the local displacement. Apply the result to the original input in one combined rotation and displacement resampling step. The preliminary interpolated stack never serves as the reader's image.

No complete scroll segmentation or sheet identity is inferred. This deliberately local construction can break down when the input contains several folds with conflicting orientations.

## Scoring and mapping back

Evaluate the released Reader v4 with frozen weights. Each sample has 17 consecutive planes at 256 × 256, with centres six voxels apart from −84 to +84. There are 29 centres. Clip each sample at its 1st and 99th percentiles and normalize by its median and median absolute deviation, using a uint8 histogram. The network combines attention-weighted depth pooling and depth maxima before its 2D encoder and decoder. Network convolutions use CUDA automatic mixed precision. This is inference only.

For a native output coordinate, rotate its displacement around index (128,128,128), subtract the interpolated local height, sample the logit field trilinearly, then apply sigmoid. Some low-weight peripheral positions can fall beyond the evaluated depth centres. The nearest final depth is used there. This effect is quantified on validation points. The resulting scores are useful for ranking and visualization and have no probability calibration against 3D labels.

## Coverage and blending

Crop centres occupy the two phases of a body-centred cubic lattice in native ZYX. They are $96k$ and $96k+(48,48,48)$ for integer triples $k$. Both phases are global and independent of the output range. For every integer position in one period, the maximum squared distance to its nearest centre is 2880. The exhaustive test covers all 96³ residues, giving a covering radius $24\sqrt5$ below 80.

Give a raw weight of one for $r\leq54$, then $[1+\cos(\pi(r-54)/26)]/2$ for $54<r<80$ and zero otherwise. Divide by the sum of all contributing weights at that lattice residue. A 48-voxel shift on each axis exchanges phases and leaves the denominator invariant. Every active position has positive support. Neither the score nor any anatomical measurement changes the blending weights. All-zero crops return zero, with the same fixed denominator. An output crop can be inferred separately, with the same centres and weights as a whole-volume run.

## Limitations

This is expensive. The two phases halve the asymptotic number of crops compared with a four-phase control at the same period. A very small box can require more intersecting crops because the stencil extends outside its edges. A processing site may need to distribute work over machines. Strong material edges, neighbouring layers, direction errors and shallow local curvature estimates can create spurious or duplicated strokes. Review predictions in adjacent planes. A stable high score does not establish a letter or its reading.