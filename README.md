# Fort Wayne pollinator landscape

Can bees find enough flower food within flying distance, in every month? This
project estimates that for any spot in Fort Wayne, Indiana, from open satellite
and map data, and reports how much the answer depends on uncertain assumptions.

![Food calendar for Headwaters Park](portfolio/headwaters/food_calendar.png)

**Case study:** [Headwaters Park Bee Forage](https://jdkio.github.io/bee-forage-map/portfolio/headwaters/)
(source in `portfolio/headwaters/`) walks through the results for Headwaters Park downtown: what the figures show, how
the pipeline works, and the modeling decisions behind it.

The model is a provisional, landscape-scale estimate. Food values are relative
units from assumed bloom curves, not field measurements, and it has not been
validated against bee surveys.

## Quick start: rebuild the Headwaters Park example

Requires Python 3.12+ and about 300 MB of free disk space for source data.

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt     # Windows: .venv\Scripts\python
```

The examples below write `python`; use the virtual environment's interpreter.

1. Download the regional rasters once (10-mile area, shared by every site):

   ```bash
   python bees.py fetch-nlcd
   python bees.py fetch-cdl
   python bees.py fetch-impervious
   python bees.py fetch-canopy
   ```

2. Download the OpenStreetMap Indiana extract (about 200 MB) from
   <https://download.geofabrik.de/north-america/us/indiana-latest.osm.pbf> and
   save it as `data/indiana-latest.osm.pbf`.

3. Build the site and its report in one step:

   ```bash
   python bees.py build-site --config config_headwaters.json
   ```

`build-site` deletes the area's previous outputs, then runs the OSM extract,
evidence fusion, the interactive map, the low/base/high lawn scenarios (June
nectar and July pollen analyses for each) and `site-report`. Results land in
`outputs/headwaters/`; the report is `outputs/headwaters/report/site_report.md`.

To check the bookkeeping without any downloads, run the tests:

```bash
python -m pip install pytest
python -m pytest -q tests
```

## Other sites

Copy `config_headwaters.json`, change `dataset_id`, `name` and `center`, and run
`build-site` with it. The optional `site_label` and `site_bed_label` settings
set the report's wording (the defaults are "home" and "in your yard"). A config
for a private location, such as a home, should stay out of Git; this repo
ignores `config_home.json` for that reason.

### Neighbourhood walk survey

How lawns and gardens are kept is the biggest remaining uncertainty. To replace
the guessed scenarios with an observation, walk a loop of nearby streets in late
spring or summer, tally front lawns as `no_flowers`, `some_flowers`, or
`lots_of_flowers`, and count lots with a real flower bed. Copy
`lawn_survey.example.json` to `data/lawn_survey.json` and enter the counts.
A survey describes one neighbourhood, so only a config with
`"use_lawn_survey": true` builds the `survey` scenario in `build-site`. When it
exists, the report uses it as the headline estimate, and the food calendar
judges agreement across every scenario it reports (low, base, high and survey).

### Reading the report

`site_report.md` gives plain-language findings, measured paving and canopy near
the site, and three figures. `food_calendar.png` shows, for each bee group and
month, whether there is enough food in every scenario, only in some, or in none,
and how far above the food-desert line the headline scenario sits; months that
are scarce across the whole study area are starred as season edges.
`food_map.png` maps food within small-bee range in each scenario on one shared
scale, with major roads, flower-patch outlines, and bee-range rings.
`what_would_help.png` estimates how much replacing some lawn with a season-long
pollinator bed would raise small-bee food (settings in `planting_ideas`), and
shows which assumption changes the July/September answer most when varied one
at a time.

### Run provenance

Every build step records a `run_id` in its `info.json`, along with the run it
was built from and a hash of `resource_model.json` (and of the walk survey).
`site-report` refuses to combine outputs from different runs, for example a
food-desert layer left over from before the landscape was rebuilt, or a cube
built with older assumptions. It also checks that every raster it reads is on
the current grid. If it refuses, rebuild with `build-site`.

## Command reference

Individual steps, for working on one stage at a time. Without `--config`,
commands use the regional `config.json` (a 10-mile radius around the city
centre).

```bash
python bees.py area                      # save the study circle
python bees.py fetch-osm                 # Overpass download (alternative to the PBF)
python bees.py extract-osm-pbf --config config_headwaters.json
python bees.py fetch-nlcd
python bees.py preview-nlcd
python bees.py fetch-cdl
python bees.py preview-cdl
python bees.py fetch-impervious
python bees.py fetch-canopy
python bees.py build-truth --config config_headwaters.json
python bees.py preview-truth --config config_headwaters.json
python bees.py interactive-map --config config_headwaters.json
python bees.py build-resources --config config_headwaters.json --scenario base
python bees.py build-food-deserts --config config_headwaters.json --scenario base --month Jun --resource nectar
python bees.py build-food-connectivity --config config_headwaters.json --scenario base --month Jun --resource nectar
python bees.py site-report --config config_headwaters.json
python bees.py preview
```

`fetch-osm` downloads separate GeoJSON layers for roads, mapped land use,
natural features, and selected managed green spaces. OSM completeness varies,
so missing features mean "not mapped here," not "absent from the landscape."
The requests are tiled (controlled by `osm_tiles_per_side`) to stay within the
resource limits of public Overpass servers, and failed requests are retried on
the same endpoint only under the limited policy below. Each successful raw tile is cached immediately,
so an interrupted download resumes without repeating completed requests.
The default acquisition policy uses one endpoint, waits ten seconds after each
successful download, stops immediately on HTTP 429, and permits only one
delayed retry after HTTP 504.

`extract-osm-pbf` is the quota-free alternative for larger work. It reads
`data/indiana-latest.osm.pbf` (the Geofabrik Indiana extract) locally and writes
the same road and natural-water GeoJSON layers expected by the fusion step.

`fetch-cdl` downloads the cached Allen County (FIPS 18003) GeoTIFF from the USDA
NASS Cropland Data Layer and crops it locally to the study circle. This avoids
the slower on-demand clipping service. Change `cdl_fips` if the study area moves
outside Allen County. The exact download URL is recorded alongside the raster.

`fetch-nlcd` uses the USGS Annual NLCD Web Coverage Service to retrieve the
actual 30 m class values for the configured year. It clips the result to the
circular study area and records the exact service request. Unlike a WMS map
image, this raster retains the numeric land-cover classes needed for analysis.

`fetch-impervious` downloads Annual NLCD fractional impervious surface (percent
paved or roofed per 30 m pixel) for `nlcd_year` from the same USGS service, and
`fetch-canopy` downloads USFS/NLCD Tree Canopy Cover for `canopy_year` (default
2021, the latest CONUS release) from MRLC. Run both with the regional
`config.json` so every smaller study area inside it can reuse the files.
`build-truth` resamples them onto each area's 10 m grid as
`landscape/impervious_fraction.tif` and `landscape/canopy_fraction.tif`.

Generated data and previews live under `data/` and `outputs/`; they are ignored
by Git because they can be regenerated. Hand-made point annotations exported
from the interactive map are not regenerable; keep them in `data/annotations/`.

Outputs are grouped by study area (`dataset_id`, or `main` when unset):

```text
outputs/
  regional/                      previews of the shared NLCD, CDL, and OSM inputs
  <area>/
    interactive_map.html
    landscape/                   cover, confidence, sources, conflicts, info.json
    resources/<scenario>/        resource_cube.tif, seasons/annual previews, info.json
    food_deserts/<scenario>/<resource>_<month>/
                                 preview.png, info.json, all_layers.tif, layers/
    connectivity/<scenario>/<resource>_<month>/
                                 preview.png, core_islands_preview.png, info.json,
                                 all_layers.tif, layers/
    report/                      site_report.md, food_calendar.png, food_map.png,
                                 what_would_help.png, site_report.json
```

## Data sources and credits

- Land cover and fractional impervious surface: USGS Annual NLCD.
- Tree canopy cover: USFS / MRLC Tree Canopy Cover.
- Crop identity: USDA NASS Cropland Data Layer.
- Roads and water: © OpenStreetMap contributors, available under the
  [Open Database License](https://www.openstreetmap.org/copyright), via the
  Geofabrik Indiana extract.
- Aerial imagery in the interactive map: Indiana Geographic Information Office
  orthophotography (CC0).

## Evidence fusion

`build-truth` creates a conservative best-estimate cover raster plus separate
source, confidence, and conflict rasters. NLCD is the complete backbone; CDL
only refines crop identity; OSM supplies road and water geometry. The 10 m
integration grid represents narrow OSM features but does not invent additional
detail inside the native 30 m NLCD/CDL pixels. See
`outputs/<area>/landscape/info.json` for source and conflict bit definitions.

`config_poc_east.json` defines a separate two-mile proof-of-concept area five
miles east of central Fort Wayne. Its OSM files in `data/` use the `poc_east_`
prefix and its outputs go to `outputs/poc_east/`, so they cannot overwrite the
eventual full-area products.

`interactive-map` creates a standalone Leaflet viewer. It uses the Indiana
Geographic Information Office's current cached orthophotography as its default
basemap and adds toggleable best-cover, conflict, OSM, and study-boundary
layers. The imagery is streamed when the HTML file is opened; it is not copied
into the project. Its point-annotation palette stores provisional labels in the
browser and exports them as GeoJSON for later segmentation and field work.

## Next interpretation step

Keep NLCD's classes as the broad-cover backbone, then combine evidence into a
separate derived classification with confidence and provenance. High-resolution
aerial imagery and field visits can later correct that derived layer without
rewriting the source data.

`build-resources` applies the editable, explicitly provisional archetype curves
in `resource_model.json` to the fused cover raster. When the impervious and
canopy layers exist, it uses them per cell (`measured_fraction_model`): a
developed cell's ground food is (1 − impervious) × (1 − ½ × canopy shading) ×
its lawn/garden mix, plus canopy × the `urban_tree` flowering curve (maples,
ornamental fruit trees, locusts, catalpa, linden); other classes are scaled by
(1 − impervious). This replaces the fixed "none" and tree shares, and it uses
`landscape/base_cover.tif` (cover before OSM roads are painted on), because
buffered roads rasterized at 10 m turn a street into a 20–30 m band and
double-count pavement that NLCD already measures. Without the layers the fixed
class mixtures are used. It writes a 36-band resource
cube (monthly daytime nectar, daytime pollen, and nighttime nectar), seasonal
map panels, an aggregate annual curve, and metadata containing the model status
and band order. These scores are scenario assumptions for validation and model
development, not field measurements.

Developed land is dominated by lawns and gardens, the least-known part of the
model, so `--scenario low|base|high` (default `base`) selects one of the lawn
scenarios in `resource_model.json`. Each developed class has a single `lawn`
share that the scenario splits into weed-free, slightly weedy, and very weedy
lawn; `garden_scale` also shifts area between lawn and garden. `base` is the
original personal-memory guess (one-third manicured, 17/30 slightly weedy,
one-tenth very weedy). Medium- and high-intensity development uses a fixed
`commercial_lawn` mix (contractor-mowed, mostly weed-free turf) in every
scenario. Each scenario writes to its own `<scenario>/` output folder; pass
the same `--scenario` to all three commands. Compare scenarios before trusting any
answer about residential areas.

`build-food-deserts` makes a deliberately lightweight accessibility product for
one month and resource channel. For each bee group in `foraging_groups` (small
solitary bees ~250 m, bumblebees ~750 m, honey bees ~1500 m) it averages the
food around every cell with an exponential distance-decay kernel,
exp(−distance / typical distance), as in the Lonsdorf et al. (2009) / InVEST
pollination model, and marks a food desert where that falls below the fixed
`desert_access_maximum`. It also
calculates distance to food patches of increasing size. A patch is connected
cells at or above the fixed `flowering_cell_minimum`, and its size is a
full-strength bloom equivalent in m². Because the thresholds are fixed instead
of percentiles, maps can be compared between months and scenarios, and a
better landscape really does show fewer deserts. They remain relative
visualization levels, not colony-survival predictions. The combined GeoTIFF is an analytical stack whose bands use different units;
generic image viewers may show it as blank. The command also writes each layer
as a full-resolution colored PNG for ordinary viewing and as a single-band
GeoTIFF for GIS use in a neighboring `layers` directory.

`build-food-connectivity` treats flowering patches of at least
`connectivity_patch_minimum_bloom_m2` as food islands and joins them when the empty gap between their edges is below a configurable
distance. Its map ladder shows how many separate food neighborhoods remain as
the allowed crossing gap grows. A deliberately loose bridge layer marks empty
cells lying near at least two otherwise separate networks. This is exploratory
landscape geometry, not a claim that a pollinator can or cannot cross a line.
It also erodes the selected food mask to create broad core islands. Narrow food
connections remain visible in grey as corridors. Islands in the same larger
network share a hue, while lighter/darker shades distinguish dependent islands;
weaker or thinner estimated connections produce larger shade changes.

The aerial-image segmentation experiments and the decision not to require
parcel-perfect visual classification are recorded in
[`SEGMENTATION_NOTES.md`](SEGMENTATION_NOTES.md).

The separation between landscape ingestion, the seasonal resource cube, and
fixed-hive/pollinator simulations is documented in
[`MODEL_ARCHITECTURE.md`](MODEL_ARCHITECTURE.md).

## Tests

Quick bookkeeping checks (scenario mixtures, the walk-survey conversion, and the
foraging kernel) need no downloaded data:

```bash
python -m pip install pytest
python -m pytest -q tests
```
