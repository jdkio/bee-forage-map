# Pollinator landscape model architecture

## Purpose

Estimate where pollinators can nest, how nectar and pollen availability change
through the year, how much of that resource is reachable from a nest or hive,
and where added wildflowers would reduce shortages or improve access.

The first model is deliberately landscape-scale. It should represent important
aggregate effects and uncertainty rather than claim exact knowledge of every
lawn weed, garden bed, or tree-shadow boundary.

## Three-stage workflow

### 1. Landscape ingestion

Build a versioned physical-cover model from open evidence:

- Annual NLCD cover, fractional impervious surface, and impervious descriptor.
- USDA Cropland Data Layer crop identity.
- OpenStreetMap roads, buildings where mapped, water, and selected land use.
- State/county parcels or building footprints when useful and available.

Known roads are hard region boundaries, although they are not necessarily hard
flight barriers. Road class can later control movement cost or mortality risk.

Residential open space should initially be estimated statistically. Subtract
known buildings, roads, water, and other impervious surfaces, then represent the
remaining area as a mixture of lawn, garden, tree, and non-resource archetypes.

The landscape output should retain source provenance, confidence, region
neighbors, and archetype probabilities. It must not contain hive behavior.

### 2. Seasonal resource product

Apply independently editable archetype curves to the landscape:

```text
region or cell × month × resource channel
```

The current proof of concept has monthly daytime nectar, daytime pollen, and
nighttime nectar. Future channels can include nighttime pollen, ground-nesting
capacity, cavity/stem-nesting capacity, or explicit uncertainty bands.

The validation products should include seasonal maps, aggregate annual curves,
and eventually an interactive date/scenario slider. Low/base/high scenarios are
preferable to one falsely precise estimate.

Current implementation:

- Assumptions: `resource_model.json`.
- Command: `python bees.py build-resources --config config_poc_east.json`.
- Output: `outputs/<area>/resources/<scenario>/resource_cube.tif`.
- Cube: 36 float32 bands on the 10 m EPSG:5070 integration grid.
- Bands 1–12: daytime nectar Jan–Dec.
- Bands 13–24: daytime pollen Jan–Dec.
- Bands 25–36: nighttime nectar Jan–Dec.
- Values: relative potential capacity per square metre, not grams and not
  post-harvest remaining resource.

Zero currently means either no modeled resource or outside the study circle;
future versions should use an explicit mask or negative NoData value.

### 3. Fixed-hive and pollinator simulation

The simulator consumes a frozen resource cube; it should never silently rebuild
the landscape. A reproducible run is the combination of landscape version,
resource-assumption version, and pollinator configuration.

For a fixed hive, model groups of foragers rather than individual bees. At each
time step:

1. Patches replenish nectar and pollen according to their seasonal capacity.
2. Scouts discover candidate patches with probability affected by distance,
   patch size/density, and prior knowledge.
3. Patch utility combines available nectar/pollen, colony demand, detectability,
   and travel cost.
4. A softmax or similar recruitment rule allocates foragers among known patches.
5. Harvest temporarily depletes resources; declining utility shifts recruitment.
6. Record shortages, trip distances, patch dependence, and switching.

Honey bees can use the same resource landscape as wild pollinators, but not the
same behavior or scale. Honey bees often fly directly to distant forage; literal
stepping stones may matter more for short-range wild bees, nest distribution,
and population persistence. Later simulations should provide guild presets for
honey bees, bumblebees, smaller solitary bees, and nocturnal pollinators.

## Resource-island questions

The model should support comparisons such as:

- Which patches dominate forage in each month?
- When do reachable nectar or pollen shortages occur?
- How far must foragers travel as nearby pulses bloom and fade?
- How dependent is a colony or nest area on one resource island?
- Where would a new wildflower patch most reduce travel or seasonal shortage?
- Does the same addition have little effect for long-range honey bees but a
  large effect for short-range wild pollinators?

The central demonstration is not that every flower is mapped. It is that added
wildflowers can improve seasonal continuity and local accessibility even when
regional annual resource totals look adequate.

## Current provisional archetypes

The first assumptions file includes weed-free and mixed lawns, typical gardens,
deciduous and evergreen trees, shrubs, grassland, pasture/hay, wetlands, crop
types, alfalfa, fallow land, and no-resource surfaces. Developed NLCD classes are
mixtures of lawn, garden, trees, and impervious/no-resource area.

These curves are structural placeholders. They are useful for exercising the
pipeline and finding implausible behavior, but they must remain visibly labeled
as assumptions until replaced or bounded by literature and regional evidence.

## Aerial segmentation lesson

Fine aerial segmentation is not required for version one. Tests of SLIC,
Felzenszwalb, and gradient watershed found Felzenszwalb best overall, while all
methods struggled with leafless trees and shadows. Mean-region-color plots were
the clearest diagnostic. Full parameters, results, and the hierarchy experiment
are preserved in `SEGMENTATION_NOTES.md`.

If revisited, use fine Felzenszwalb regions, preserve a spatial merge hierarchy,
and keep annotation—manual, classifier-based, or vision-AI-based—separate from
segmentation. Use roads/water and image-gradient strength to constrain merges.

## Next concrete steps

1. Done: Annual NLCD fractional impervious and USFS tree canopy now set
   per-cell paving and canopy (`measured_fraction_model`). Still open: the
   impervious descriptor (roads vs. buildings) and parcels.
2. Improve residential lawn/garden shares with parcels, aerial samples, or a
   short neighbourhood walk survey (the biggest remaining uncertainty).
3. Extend the low/base/high lawn scenarios (now implemented with `--scenario`) to
   other uncertain archetypes, without changing the landscape layer.
4. Add an interactive seasonal resource viewer or date slider.
5. Implement a minimal fixed-hive simulation on the proof-of-concept cube.
6. Compare the baseline with one or more hypothetical wildflower additions.
