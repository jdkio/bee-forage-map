# Aerial segmentation experiments

## Why this was tested

The project needs a landscape-scale estimate of where bees can nest, find food,
and move between resource patches. Aerial segmentation was tested as one way to
separate residential lawns, roofs, roads, gardens, and open vegetation before
assigning ecological-resource values.

This was a feasibility experiment, not a decision that every parcel must be
mapped exactly.

## Test area and imagery

- Area: the annotated east Fort Wayne proof-of-concept neighborhood.
- Image: Indiana Geographic Information Office current orthophotography.
- Mosaic: 2048 by 2048 pixels, approximately 611 by 611 metres.
- Existing broad evidence: Annual NLCD, CDL, OSM roads/water, source confidence,
  and source conflicts.
- Existing annotations: 30 points (21 lawn, 4 garden, 5 wet/open habitat).

## Initial methods

Three initial segmentation methods were compared at roughly equal region counts.

| Method | Important parameters | Actual regions |
| --- | --- | ---: |
| Fine SLIC | `n_segments=10000`, `compactness=0.45`, `sigma=0.2`, `min_size_factor=0.15` | 9,066 |
| Felzenszwalb | `scale=240`, `sigma=0.45`, `min_size=24` | 9,845 |
| Lab-gradient watershed | `markers=10000`, `compactness=0.0004` | 10,404 |

Mean-color renderings were more diagnostic than boundary overlays: successful
regions preserve recognizable roofs, roads, and yards when every region is
replaced by its average color. Poor segmentation makes those objects dissolve
into visual noise.

### Results

- Felzenszwalb worked best overall. It followed roofs, roads, driveways, and
  broad color boundaries more naturally, and allowed useful variation in region
  size.
- SLIC retained too much spatial regularity and often followed tree texture and
  shadow patterns rather than object boundaries.
- Gradient watershed followed strong edges but divided lawns and tree-covered
  areas excessively and was influenced by marker placement.
- All three struggled under leafless trees and strong shadows. Those are genuine
  image boundaries, so a color-only method cannot reliably know that a shaded
  and unshaded lawn are the same land use.

The full Felzenszwalb result had a median region size of 71 pixels, a 95th
percentile of 1,753 pixels, and a largest region covering 0.629 percent of the
image.

## Hierarchical merging experiment

A separate experiment began with 2,401 evidence-aware SLIC regions and merged
only spatial neighbors. Each region contained color, color spread, gradient
direction, local-binary-pattern texture, area, and broad GIS evidence features.

The first average-link method produced one huge bland background region. A
Ward-style size penalty prevented that failure. The improved hierarchy retained
the complete binary merge tree (2,321 merges) and saved views at 800, 250, and
80 regions. The largest region occupied 1.05, 4.48, and 7.8 percent of the image
at those respective levels.

This validated the idea of preserving a merge hierarchy and keeping annotations
separate. If segmentation is revisited, Felzenszwalb regions should replace the
SLIC leaves; image-gradient strength and known roads/water should constrain
later neighbor merges.

## Decision

Do not make fine-grained aerial segmentation a prerequisite for the first bee
landscape model.

For the initial model:

1. Use open vector/raster data to identify buildings, roads, water, cropland,
   forest, wetlands, and other broad cover.
2. Treat the remaining residential open space as an estimated lawn/open-space
   fraction rather than attempting to delineate every lawn and garden visually.
3. Represent residential floral resources statistically, including scenarios
   for weed-free lawns, resource-bearing lawns, and average garden area per lot.
4. Carry those assumptions and uncertainty into resource, nesting, and
   connectivity calculations.
5. Retain aerial imagery for visual validation and targeted corrections, not as
   the sole source of parcel-level truth.

This keeps the model aligned with its purpose: estimating overall bee forage,
nesting opportunity, and landscape connectivity without implying unsupported
fine-scale accuracy.

## Reproducibility notes

The experiments used `scikit-image 0.26.0` with NumPy, SciPy, scikit-learn,
Pillow, Rasterio, and the existing project GIS stack. `scikit-image` was added
to the shared Python environment during the spike. The essential algorithms are:

```python
segmentation.slic(...)
segmentation.felzenszwalb(...)
segmentation.watershed(...)
segmentation.mark_boundaries(...)
```

Region mean images can be generated efficiently with `numpy.bincount` sums per
region. Avoid repeatedly masking the full raster once per region; that made the
first feature-extraction and rendering implementations unnecessarily slow.

Generated spike plots and arrays were intentionally not made project inputs.
The numerical results and parameters above are sufficient to reproduce the
comparison if fine segmentation becomes useful later.
