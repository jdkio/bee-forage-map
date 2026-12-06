#!/usr/bin/env python3
"""Fort Wayne pollinator landscape: from open land-cover and map data to a
month-by-month estimate of the flower food bees can reach from a site.

Stages: acquire evidence layers, fuse them on a 10 m grid, apply seasonal bloom
curves under lawn scenarios, map reachable food and food patches, and write a
plain-language site report. Run `python bees.py --help` for the commands.
"""

import argparse
import hashlib
import json
import re
import shutil
import time
import uuid
from pathlib import Path

import contextily as cx
import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import osm2geojson
import osmium
import pandas as pd
import rasterio
import requests
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, label
from scipy.signal import fftconvolve
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgba
from folium.plugins import MousePosition
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.mask import mask
from rasterio.transform import from_origin
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely import wkb
from shapely.geometry import LineString, Point, box


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

OSM_QUERIES = {
    "roads": 'way["highway"]({bbox});',
    "landuse": 'wr["landuse"]({bbox});',
    "natural": 'wr["natural"]({bbox});',
    "managed_green": (
        'wr["leisure"~"^(garden|park|golf_course|nature_reserve)$"]({bbox});'
        'wr["amenity"~"^(grave_yard|school|hospital)$"]({bbox});'
    ),
}


def load_config(path):
    with open(path) as f:
        return json.load(f)


def dataset_prefix(config):
    dataset_id = config.get("dataset_id", "").strip()
    return f"{dataset_id}_" if dataset_id else ""


def osm_path(config, name):
    return DATA / f"{dataset_prefix(config)}osm_{name}.geojson"


def area_dir(config, *parts):
    """Return (and create) outputs/<dataset_id>/<parts...> for one study area."""
    directory = OUTPUTS.joinpath(config.get("dataset_id", "").strip() or "main", *parts)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def regional_dir():
    """Previews of the shared regional source rasters, independent of study area."""
    directory = OUTPUTS / "regional"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def truth_path(config, name):
    return area_dir(config, "landscape") / name


def resource_dir(config, scenario):
    return area_dir(config, "resources", scenario)


def analysis_dir(config, kind, scenario, resource, month_name):
    return area_dir(config, kind, scenario, f"{resource}_{month_name.lower()}")


# --- Run provenance -------------------------------------------------------
# Each build step stamps its info.json with a fresh run_id and the run_id of the
# product it was built from, plus a hash of the assumptions it used. The site
# report follows that chain so it never combines outputs from different runs.

def new_run_id():
    return uuid.uuid4().hex


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_sha256():
    return file_sha256(ROOT / "resource_model.json")


def read_info(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


def run_consistency_problems(landscape, resources, analyses, current_model, current_survey=None):
    """List reasons the given outputs do not come from one consistent run.

    landscape: landscape info.json dict (or None).
    resources: {scenario: resource info.json dict or None}.
    analyses:  {label: (scenario, analysis info.json dict or None)}.
    current_model / current_survey: sha256 of resource_model.json and of the
    walk-survey file as they are now (survey may be None when absent).
    """
    rebuild = "rebuild it with the current build-truth / build-resources / build-* commands"
    problems = []
    landscape_id = (landscape or {}).get("run_id")
    if not landscape_id:
        problems.append(f"landscape/info.json has no run_id; {rebuild}")
    for scenario, info in resources.items():
        where = f"resources/{scenario}"
        if not info or not info.get("run_id"):
            problems.append(f"{where} has no run provenance; {rebuild}")
            continue
        if landscape_id and info.get("landscape_run_id") != landscape_id:
            problems.append(f"{where} was built from a different landscape run than landscape/")
        if info.get("model_sha256") != current_model:
            problems.append(f"{where} was built with a different resource_model.json")
        if scenario == "survey" and info.get("survey_sha256") != current_survey:
            problems.append(f"{where} was built from a different walk survey")
    for label_, (scenario, info) in analyses.items():
        if not info or not info.get("resource_run_id"):
            problems.append(f"{label_} has no run provenance; {rebuild}")
            continue
        resource = resources.get(scenario) or {}
        if info["resource_run_id"] != resource.get("run_id"):
            problems.append(f"{label_} was built from an older resources/{scenario} run")
        if info.get("model_sha256") != current_model:
            problems.append(f"{label_} was built with a different resource_model.json")
    return problems


def check_grid(path, transform, shape):
    """Raise if a raster is not on the study area's current grid."""
    with rasterio.open(path) as source:
        if source.transform != transform or source.shape != tuple(shape):
            raise ValueError(f"{path} is not on the current landscape grid; rebuild it")


def classify_agreement(values_by_scenario, line):
    """Per month: 'enough' if every scenario is at/above the line, 'desert' if
    every scenario is below it, otherwise 'depends'."""
    stacked = np.asarray(list(values_by_scenario.values()), dtype=float)
    worst, best = stacked.min(axis=0), stacked.max(axis=0)
    return ["enough" if lo >= line else "desert" if hi < line else "depends"
            for lo, hi in zip(worst, best)]


LAWN_SURVEY_PATH = DATA / "lawn_survey.json"
SCENARIO_CHOICES = ["low", "base", "high", "survey"]


def survey_lawn_scenario(model, path=LAWN_SURVEY_PATH):
    """Turn a neighbourhood walk tally into a lawn scenario.

    Lawn categories map to the lawn archetypes. garden_scale compares the share
    of lots with real flower beds with the share the base scenario implies.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"No walk survey at {path}; copy lawn_survey.example.json there and fill it in"
        )
    survey = load_config(path)
    lawns = survey["lawns"]
    total = sum(lawns.values())
    if total <= 0:
        raise ValueError("The walk survey needs at least one lawn")
    mapping = model["lawn_survey"]["categories"]
    lawn_mix = {}
    for category, count in lawns.items():
        if category not in mapping:
            raise ValueError(f"Unknown survey lawn category {category!r}; use {sorted(mapping)}")
        archetype = mapping[category]
        lawn_mix[archetype] = lawn_mix.get(archetype, 0.0) + count / total
    lots = survey["lots_surveyed"]
    bed_share = survey["lots_with_flower_beds"] / lots if lots else 0.0
    garden_scale = bed_share / model["lawn_survey"]["base_bed_share"]
    return {
        "note": f"walk survey of {lots} lots ({survey.get('date', 'undated')})",
        "lawn_mix": lawn_mix,
        "garden_scale": max(garden_scale, 0.0),
    }


def lawn_scenario_settings(model, scenario):
    """Settings for a named lawn scenario, including the walk-survey one."""
    if scenario == "survey":
        return survey_lawn_scenario(model)
    scenarios = model["lawn_scenarios"]
    if scenario not in scenarios or scenario in ("description", "default"):
        choices = [name for name in scenarios if name not in ("description", "default")]
        raise ValueError(f"Unknown lawn scenario {scenario!r}; choose from {choices + ['survey']}")
    return scenarios[scenario]


def scenario_mixtures(model, scenario):
    """Expand each truth code's generic 'lawn' share using a lawn scenario.

    The scenario's garden_scale multiplies the garden share, and the change in
    area is taken from or returned to the lawn share so mixtures still sum to 1.
    """
    settings = lawn_scenario_settings(model, scenario)
    lawn_mix = settings["lawn_mix"]
    if not np.isclose(sum(lawn_mix.values()), 1, atol=1e-5):
        raise ValueError(f"Lawn scenario {scenario!r} lawn_mix must sum to 1")
    expanded = {}
    for code, mixture in model["truth_code_mixtures"].items():
        mixture = dict(mixture)
        lawn = mixture.pop("lawn", 0.0)
        if lawn and "garden_typical" in mixture:
            garden = mixture["garden_typical"]
            new_garden = min(garden * settings["garden_scale"], garden + lawn)
            lawn -= new_garden - garden
            mixture["garden_typical"] = new_garden
        for archetype_name, share in lawn_mix.items():
            if lawn:
                mixture[archetype_name] = mixture.get(archetype_name, 0.0) + lawn * share
        commercial = mixture.pop("lawn_commercial", 0.0)
        if commercial:
            for archetype_name, share in model["commercial_lawn"]["lawn_mix"].items():
                mixture[archetype_name] = mixture.get(archetype_name, 0.0) + commercial * share
        expanded[code] = mixture
    return expanded


def read_resource_band(config, resource, month_name, scenario):
    """Read one month/channel from a scenario's resource cube plus the study mask."""
    model = load_config(ROOT / "resource_model.json")
    months = model["months"]
    channels = ["nectar", "pollen", "night_nectar"]
    if month_name not in months:
        raise ValueError(f"Unknown month {month_name!r}; choose from {months}")
    if resource not in channels:
        raise ValueError(f"Unknown resource {resource!r}; choose from {channels}")
    cube_path = resource_dir(config, scenario) / "resource_cube.tif"
    if not cube_path.exists():
        raise FileNotFoundError(f"Run build-resources --scenario {scenario} first")
    band = channels.index(resource) * len(months) + months.index(month_name) + 1
    with rasterio.open(cube_path) as source:
        food = source.read(band).astype(np.float32)
        profile = source.profile.copy()
        bounds = source.bounds
        transform = source.transform
    with rasterio.open(truth_path(config, "cover.tif")) as source:
        study_mask = source.read(1) != 0
    return model, cube_path, food, profile, bounds, transform, study_mask


def save_colored_layer_png(path, values, valid_mask, cmap="viridis", categorical=False):
    """Save a full-resolution analysis layer as an ordinary transparent PNG."""
    rgba = np.zeros((*values.shape, 4), dtype=np.float32)
    valid = valid_mask & np.isfinite(values)
    if not np.any(valid):
        plt.imsave(path, rgba)
        return
    if categorical:
        maximum = max(int(np.nanmax(values[valid])), 1)
        normalized = np.mod(values, maximum + 1) / maximum
    else:
        low, high = np.nanpercentile(values[valid], [1, 99])
        if np.isclose(low, high):
            low, high = float(np.nanmin(values[valid])), float(np.nanmax(values[valid]))
        if np.isclose(low, high):
            high = low + 1
        normalized = np.clip((values - low) / (high - low), 0, 1)
    rgba[valid] = plt.get_cmap(cmap)(normalized[valid])
    rgba[valid, 3] = 1
    plt.imsave(path, rgba)


def food_network_colors(count):
    """Return the fixed high-contrast rank palette used in every network plot."""
    base = [
        "#f03b20", "#2166ac", "#1a9850", "#762a83", "#fdae61",
        "#00a6ca", "#d73027", "#7b3294", "#4d9221", "#e08214",
        "#0571b0", "#c51b7d", "#5aae61", "#b35806", "#01665e",
    ]
    if count > len(base):
        extra = [plt.get_cmap("turbo")(x) for x in np.linspace(0.05, 0.95, count - len(base))]
        base.extend(extra)
    return np.asarray([to_rgba(color) for color in base[:count]])


def save_food_network_png(path, network_map, valid_mask, count):
    """Save ranked food networks with the same colors used in the preview."""
    rgba = np.zeros((*network_map.shape, 4), dtype=np.float32)
    colors = food_network_colors(count)
    for network_rank in range(1, count + 1):
        rgba[valid_mask & (network_map == network_rank)] = colors[network_rank - 1]
    plt.imsave(path, rgba)


def core_island_rgba(core_map, network_map, island_shades, network_count):
    """Color eroded food islands by network hue and within-network shade."""
    rgba = np.zeros((*core_map.shape, 4), dtype=np.float32)
    network_colors = food_network_colors(network_count)
    for island_id, (network_id, shade) in island_shades.items():
        base = network_colors[network_id - 1, :3]
        if shade >= 0:
            color = base + (1 - base) * shade
        else:
            color = base * (1 + shade)
        rgba[core_map == island_id, :3] = np.clip(color, 0, 1)
        rgba[core_map == island_id, 3] = 1
    return rgba


def study_area(config):
    center = config["center"]
    point = gpd.GeoSeries(
        [Point(center["longitude"], center["latitude"])], crs="EPSG:4326"
    )
    # Fort Wayne is in UTM zone 16N. Buffer in metres, then return WGS84.
    radius_m = config["radius_miles"] * 1609.344
    geometry = point.to_crs("EPSG:26916").buffer(radius_m).to_crs("EPSG:4326")
    return gpd.GeoDataFrame(
        {"name": [config["name"]], "radius_miles": [config["radius_miles"]]},
        geometry=geometry,
        crs="EPSG:4326",
    )


def save_study_area(area, config):
    DATA.mkdir(exist_ok=True)
    area.to_file(DATA / f"{dataset_prefix(config)}study_area.geojson", driver="GeoJSON")


def overpass_query(query, url):
    """Make a deliberately conservative request to one public endpoint."""
    error = None
    for attempt in range(2):
        try:
            response = requests.post(
                url,
                data={"data": query},
                headers={"User-Agent": "fort-wayne-pollinator-map/0.1 (local research project)"},
                timeout=60,
            )
            response.raise_for_status()
            return response.json(), url
        except (requests.RequestException, ValueError) as exc:
            error = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status == 429:
                raise RuntimeError(f"Overpass rate-limited this run; stop and resume later: {exc}")
            if status == 504 and attempt == 0:
                print("  Overpass returned 504; waiting 60 seconds before one retry", flush=True)
                time.sleep(60)
                continue
            raise RuntimeError(f"Overpass request failed; cached tiles are safe: {exc}")
    raise RuntimeError(f"Overpass request failed; cached tiles are safe: {error}")


def fetch_osm(config, force=False, selected_layer=None):
    area = study_area(config)
    save_study_area(area, config)
    west, south, east, north = area.total_bounds
    area_shape = area.geometry.iloc[0]
    tiles_per_side = config.get("osm_tiles_per_side", 4)
    request_delay = config.get("osm_request_delay_seconds", 10)
    configured_endpoint = config.get("osm_endpoint", OVERPASS_URLS[0])
    lon_edges = [west + (east - west) * i / tiles_per_side for i in range(tiles_per_side + 1)]
    lat_edges = [south + (north - south) * i / tiles_per_side for i in range(tiles_per_side + 1)]

    queries = OSM_QUERIES.items()
    if selected_layer:
        queries = [(selected_layer, OSM_QUERIES[selected_layer])]
    for name, body in queries:
        destination = osm_path(config, name)
        if destination.exists() and not force:
            print(f"Skipping OSM {name}; {destination.name} already exists")
            continue
        print(f"Fetching OSM {name} ...", flush=True)
        pieces = []
        endpoints = set()
        for row in range(tiles_per_side):
            for column in range(tiles_per_side):
                bbox = (
                    f"{lat_edges[row]},{lon_edges[column]},"
                    f"{lat_edges[row + 1]},{lon_edges[column + 1]}"
                )
                query = (
                    f"[out:json][timeout:180];({body.format(bbox=bbox)});"
                    f"out geom({bbox});"
                )
                cache_dir = DATA / "osm_tile_cache" / name
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_key = hashlib.sha256(query.encode()).hexdigest()[:16]
                cache_path = cache_dir / f"{cache_key}.json"
                if cache_path.exists():
                    cached = json.loads(cache_path.read_text())
                    raw = cached["response"]
                    used_endpoint = cached["endpoint"]
                    status = "cached"
                else:
                    raw, used_endpoint = overpass_query(query, configured_endpoint)
                    cache_path.write_text(json.dumps({"endpoint": used_endpoint, "response": raw}))
                    status = "downloaded"
                endpoints.add(used_endpoint)
                geojson = osm2geojson.json2geojson(raw)
                piece = gpd.GeoDataFrame.from_features(geojson["features"], crs="EPSG:4326")
                if not piece.empty:
                    pieces.append(piece)
                print(
                    f"  tile {row * tiles_per_side + column + 1}/{tiles_per_side ** 2} "
                    f"({status})", flush=True,
                )
                if status == "downloaded":
                    time.sleep(request_delay)
        layer = gpd.GeoDataFrame(
            pd.concat(pieces, ignore_index=True) if pieces else [], crs="EPSG:4326"
        )
        if not layer.empty:
            if "id" in layer.columns:
                layer = layer.drop_duplicates(subset="id")
            layer = layer[layer.geometry.notna()]
            layer = gpd.clip(layer, area_shape)
            layer["source"] = "OpenStreetMap"
            layer["source_endpoint"] = ", ".join(sorted(endpoints))
            layer["retrieved_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        layer.to_file(destination, driver="GeoJSON")
        print(f"  saved {len(layer):,} features")


INDIANA_PBF_URL = "https://download.geofabrik.de/north-america/us/indiana-latest.osm.pbf"


def extract_osm_pbf(config):
    """Extract roads and water locally from the downloaded Indiana OSM PBF."""
    pbf_path = DATA / "indiana-latest.osm.pbf"
    if not pbf_path.exists():
        raise FileNotFoundError(f"Missing {pbf_path}; download it from {INDIANA_PBF_URL}")
    area = study_area(config)
    save_study_area(area, config)
    west, south, east, north = area.total_bounds
    bounds_shape = box(west, south, east, north)
    factory = osmium.geom.WKBFactory()

    class ExtractHandler(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.roads = []
            self.water = []

        def way(self, way):
            highway = way.tags.get("highway")
            if not highway:
                return
            try:
                coordinates = [(node.lon, node.lat) for node in way.nodes]
            except osmium.InvalidLocationError:
                return
            if len(coordinates) < 2:
                return
            geometry = LineString(coordinates)
            if geometry.intersects(bounds_shape):
                self.roads.append(
                    {"type": "way", "id": int(way.id), "tags": dict(way.tags), "geometry": geometry}
                )

        def area(self, osm_area):
            if osm_area.tags.get("natural") != "water":
                return
            try:
                geometry = wkb.loads(factory.create_multipolygon(osm_area), hex=True)
            except (RuntimeError, ValueError):
                return
            if geometry.intersects(bounds_shape):
                self.water.append(
                    {"type": "area", "id": int(osm_area.id), "tags": dict(osm_area.tags), "geometry": geometry}
                )

    print(f"Scanning {pbf_path.name} locally for roads and water ...", flush=True)
    handler = ExtractHandler()
    handler.apply_file(str(pbf_path), locations=True)
    retrieved = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for name, records in [("roads", handler.roads), ("natural", handler.water)]:
        layer = gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")
        if not layer.empty:
            layer = gpd.clip(layer, area.geometry.iloc[0])
            layer["source"] = "OpenStreetMap via Geofabrik Indiana extract"
            layer["source_endpoint"] = "https://download.geofabrik.de/north-america/us/indiana.html"
            layer["retrieved_utc"] = retrieved
        layer.to_file(osm_path(config, name), driver="GeoJSON")
        print(f"  saved {len(layer):,} {name} features", flush=True)


def fetch_cdl(config):
    """Download a county CDL raster, then crop it locally to the study area."""
    area = study_area(config)
    save_study_area(area, config)
    DATA.mkdir(exist_ok=True)
    year = config["cdl_year"]
    fips = config.get("cdl_fips", "18003")
    file_url = (
        "https://nassgeodata.gmu.edu/webservice/nass_data_cache/byfips/"
        f"CDL_{year}_{fips}.tif"
    )
    print(f"Downloading USDA CDL {year} for county FIPS {fips} ...", flush=True)
    response = requests.get(file_url, timeout=180)
    response.raise_for_status()
    source_path = DATA / f"cdl_{year}_{fips}_county.tif"
    source_path.write_bytes(response.content)
    path = DATA / f"cdl_{year}.tif"
    with rasterio.open(source_path) as source:
        projected_area = area.to_crs(source.crs)
        clipped, clipped_transform = mask(source, projected_area.geometry, crop=True, nodata=0)
        profile = source.profile.copy()
        profile.update(
            height=clipped.shape[1], width=clipped.shape[2],
            transform=clipped_transform, nodata=0, compress="deflate",
        )
        colormap = source.colormap(1)
        with rasterio.open(path, "w", **profile) as destination:
            destination.write(clipped)
            destination.write_colormap(1, colormap)
    source_path.unlink()

    flat = clipped[0]
    counts = pd.Series(flat[flat != 0]).value_counts().sort_index()
    pixel_area_ha = abs(profile["transform"].a * profile["transform"].e) / 10000
    summary = pd.DataFrame({"class_code": counts.index, "pixels": counts.values})
    summary["class_name"] = summary["class_code"].map(
        lambda code: CDL_CLASSES.get(code, f"CDL class {code}")
    )
    summary["area_hectares"] = summary["pixels"] * pixel_area_ha
    summary["percent"] = 100 * summary["pixels"] / summary["pixels"].sum()
    summary.to_csv(DATA / f"cdl_{year}_summary.csv", index=False)
    metadata = {
        "source": "USDA NASS Cropland Data Layer via CropScape",
        "year": year,
        "county_fips": fips,
        "download_url": file_url,
        "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (DATA / f"cdl_{year}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {path} ({len(response.content) / 1e6:.1f} MB downloaded)")


CDL_CLASSES = {
    1: "Corn", 5: "Soybeans", 13: "Popcorn corn", 24: "Winter wheat",
    26: "Dbl crop winter wheat/soybeans", 27: "Rye", 28: "Oats",
    36: "Alfalfa", 37: "Other hay/non-alfalfa", 48: "Watermelons",
    61: "Fallow/idle cropland", 111: "Open water",
    121: "Developed, open space", 122: "Developed, low intensity",
    123: "Developed, medium intensity", 124: "Developed, high intensity",
    131: "Barren", 141: "Deciduous forest", 142: "Evergreen forest",
    143: "Mixed forest", 152: "Shrubland", 176: "Grassland/pasture",
    190: "Woody wetlands", 195: "Herbaceous wetlands",
}


def make_cdl_preview(config):
    year = config["cdl_year"]
    path = DATA / f"cdl_{year}.tif"
    if not path.exists():
        raise FileNotFoundError(f"Run fetch-cdl first; missing {path}")
    with rasterio.open(path) as source:
        values = source.read(1)
        bounds = source.bounds
        crs = source.crs
        colormap = source.colormap(1)
    rgba = np.zeros((*values.shape, 4), dtype=np.uint8)
    for code in np.unique(values):
        rgba[values == code] = colormap.get(int(code), (0, 0, 0, 0))
    rgba[values == 0, 3] = 0
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(
        rgba, extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
        origin="upper",
    )
    study_area(config).to_crs(crs).boundary.plot(ax=ax, color="#111111", linewidth=1.0)
    counts = pd.Series(values[values != 0].ravel()).value_counts()
    handles = [
        plt.Line2D(
            [0], [0], marker="s", linestyle="", color=np.array(colormap[int(code)]) / 255,
            label=CDL_CLASSES.get(int(code), f"CDL class {code}"), markersize=8,
        )
        for code in counts.index[:12]
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.9)
    ax.set_title(f"Fort Wayne study area — USDA Cropland Data Layer {year}")
    ax.set_axis_off()
    output = regional_dir() / f"cdl_{year}_preview.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    print(f"Saved {output}")


TRUTH_CLASSES = {
    11: ("Water", "#466b9f"),
    21: ("Developed, open space", "#dec5c5"),
    22: ("Developed, low intensity", "#d99282"),
    23: ("Developed, medium intensity", "#eb0000"),
    24: ("Developed, high intensity", "#ab0000"),
    31: ("Barren land", "#b3ac9f"),
    41: ("Deciduous forest", "#68ab5f"),
    42: ("Evergreen forest", "#1c5f2c"),
    43: ("Mixed forest", "#b5c58f"),
    52: ("Shrub/scrub", "#ccb879"),
    71: ("Grassland/herbaceous", "#dfdfc2"),
    81: ("Pasture/hay", "#dcd939"),
    82: ("Cultivated crop, unspecified", "#ab6c28"),
    90: ("Woody wetlands", "#b8d9eb"),
    95: ("Herbaceous wetlands", "#6c9fb8"),
    201: ("Corn", "#ffd400"),
    205: ("Soybeans", "#267300"),
    213: ("Popcorn corn", "#e8b900"),
    224: ("Winter wheat", "#a87000"),
    226: ("Winter wheat/soybeans", "#d69ebc"),
    227: ("Rye", "#a15889"),
    228: ("Oats", "#73004c"),
    236: ("Alfalfa", "#ffa8e3"),
    237: ("Other hay", "#a5f58d"),
    248: ("Watermelons", "#ff6666"),
    261: ("Fallow/idle cropland", "#b3b3b3"),
    300: ("Major road", "#292929"),
    301: ("Local road", "#666666"),
    302: ("Track/path/service road", "#9a9a9a"),
}

CDL_CROP_CODES = {1, 5, 13, 24, 26, 27, 28, 36, 37, 48, 61}
CDL_TO_TRUTH = {code: 200 + code for code in CDL_CROP_CODES}
ROAD_MAJOR = {"motorway", "trunk", "primary", "secondary"}
ROAD_MINOR = {"tertiary", "residential", "unclassified", "living_street"}


def parse_tags(value):
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}
    try:
        return json.loads(value.replace("'", '"'))
    except json.JSONDecodeError:
        return {}


def write_raster(path, array, transform, crs, nodata, dtype=None):
    profile = {
        "driver": "GTiff", "height": array.shape[0], "width": array.shape[1],
        "count": 1, "dtype": dtype or array.dtype, "crs": crs,
        "transform": transform, "nodata": nodata, "compress": "deflate",
    }
    with rasterio.open(path, "w", **profile) as destination:
        destination.write(array, 1)


def build_truth(config):
    """Fuse source evidence without applying ecological-resource scores."""
    year = config["nlcd_year"]
    nlcd_path = DATA / f"nlcd_{year}.tif"
    cdl_path = DATA / f"cdl_{config['cdl_year']}.tif"
    for path in [nlcd_path, cdl_path, osm_path(config, "roads"), osm_path(config, "natural")]:
        if not path.exists():
            raise FileNotFoundError(f"Missing source layer: {path}")

    area = study_area(config).to_crs("EPSG:5070")
    west, south, east, north = area.total_bounds
    resolution = 10
    width = int(np.ceil((east - west) / resolution))
    height = int(np.ceil((north - south) / resolution))
    transform = from_origin(west, north, resolution, resolution)
    shape = (height, width)

    def resample(path, nodata):
        output = np.full(shape, nodata, dtype=np.uint16)
        with rasterio.open(path) as source:
            reproject(
                source=source.read(1), destination=output,
                src_transform=source.transform, src_crs=source.crs,
                src_nodata=source.nodata, dst_transform=transform,
                dst_crs="EPSG:5070", dst_nodata=nodata,
                resampling=Resampling.nearest,
            )
        return output

    nlcd = resample(nlcd_path, 250)
    cdl = resample(cdl_path, 0)
    inside = rasterize(
        [(area.geometry.iloc[0], 1)], out_shape=shape, transform=transform,
        fill=0, dtype=np.uint8,
    ).astype(bool)
    truth = nlcd.copy()
    truth[~inside] = 0
    confidence = np.where(inside & (nlcd != 250), 2, 0).astype(np.uint8)
    sources = np.where(inside & (nlcd != 250), 1, 0).astype(np.uint8)
    conflicts = np.zeros(shape, dtype=np.uint8)

    cdl_crop = np.isin(cdl, list(CDL_CROP_CODES)) & inside
    nlcd_ag = np.isin(nlcd, [81, 82])
    for cdl_code, truth_code in CDL_TO_TRUTH.items():
        truth[(cdl == cdl_code) & cdl_crop] = truth_code
    sources[cdl_crop] |= 2
    confidence[cdl_crop & nlcd_ag] = 3
    confidence[cdl_crop & ~nlcd_ag] = 1
    conflicts[cdl_crop & ~nlcd_ag] |= 1
    nlcd_crop_cdl_nonag = (nlcd == 82) & ~cdl_crop & inside
    conflicts[nlcd_crop_cdl_nonag] |= 2
    confidence[nlcd_crop_cdl_nonag] = 1
    sources[nlcd_crop_cdl_nonag] |= 2

    # Cover before OSM roads are painted on. Buffered roads rasterized with
    # all_touched become 20-30 m bands on the 10 m grid, so the resource model
    # uses this layer plus measured impervious fraction instead of road codes.
    base_cover = truth.copy()

    roads = gpd.read_file(osm_path(config, "roads")).to_crs("EPSG:5070")
    roads = roads[roads.geometry.geom_type.isin(["LineString", "MultiLineString"])]
    road_shapes = {300: [], 301: [], 302: []}
    widths = {300: 8, 301: 5, 302: 2}
    for row in roads.itertuples():
        highway = parse_tags(row.tags).get("highway", "")
        code = 300 if highway in ROAD_MAJOR else 301 if highway in ROAD_MINOR else 302
        road_shapes[code].append(row.geometry.buffer(widths[code]))
    for code in [302, 301, 300]:
        mask_values = rasterize(
            [(geometry, 1) for geometry in road_shapes[code]], out_shape=shape,
            transform=transform, fill=0, all_touched=True, dtype=np.uint8,
        ).astype(bool) & inside
        conflicts[mask_values & np.isin(truth, [11, 90, 95])] |= 8
        truth[mask_values] = code
        confidence[mask_values] = 2  # location high; buffered physical width estimated
        sources[mask_values] |= 4

    natural = gpd.read_file(osm_path(config, "natural")).to_crs("EPSG:5070")
    water_geometries = []
    for row in natural.itertuples():
        tags = parse_tags(row.tags)
        if tags.get("natural") == "water" and row.geometry.geom_type in ["Polygon", "MultiPolygon"]:
            water_geometries.append(row.geometry)
    water = rasterize(
        [(geometry, 1) for geometry in water_geometries], out_shape=shape,
        transform=transform, fill=0, all_touched=True, dtype=np.uint8,
    ).astype(bool) & inside
    conflicts[water & ~np.isin(truth, [11, 90, 95])] |= 4
    truth[water] = 11
    base_cover[water] = 11
    confidence[water] = 3
    sources[water] |= 8

    fraction_notes = {}
    for kind, spec in FRACTION_LAYERS.items():
        year = config.get(spec["year_key"], spec["default_year"])
        path = fraction_layer_path(kind, year)
        if not path.exists():
            print(f"  {kind} layer missing ({path.name}); run fetch-{kind} for measured fractions")
            continue
        percent = np.full(shape, 255, dtype=np.uint8)
        with rasterio.open(path) as source:
            reproject(
                source=source.read(1), destination=percent,
                src_transform=source.transform, src_crs=source.crs, src_nodata=255,
                dst_transform=transform, dst_crs="EPSG:5070", dst_nodata=255,
                resampling=Resampling.nearest,
            )
        fraction = np.where(percent <= 100, percent / 100.0, np.nan).astype(np.float32)
        fraction[~inside] = np.nan
        missing = inside & np.isnan(fraction)
        write_raster(truth_path(config, f"{kind}_fraction.tif"), fraction, transform, "EPSG:5070", np.nan)
        fraction_notes[kind] = {
            "source": spec["source"], "year": year,
            "missing_cells_inside": int(missing.sum()),
        }


    write_raster(truth_path(config, "cover.tif"), truth.astype(np.uint16), transform, "EPSG:5070", 0)
    write_raster(
        truth_path(config, "base_cover.tif"), base_cover.astype(np.uint16), transform, "EPSG:5070", 0
    )
    write_raster(truth_path(config, "confidence.tif"), confidence, transform, "EPSG:5070", 0)
    write_raster(truth_path(config, "sources.tif"), sources, transform, "EPSG:5070", 0)
    write_raster(truth_path(config, "conflicts.tif"), conflicts, transform, "EPSG:5070", 0)
    metadata = {
        "integration_grid_m": 10,
        "warning": "A 10 m integration grid does not increase the native 30 m resolution of NLCD/CDL.",
        "source_bits": {"1": "NLCD", "2": "CDL", "4": "OSM roads", "8": "OSM water"},
        "conflict_bits": {
            "1": "CDL crop but NLCD non-agricultural", "2": "NLCD crop but CDL non-crop",
            "4": "OSM water but prior cover non-water/non-wetland",
            "8": "OSM road intersects water or wetland",
        },
        "confidence": {"1": "low/conflict", "2": "medium", "3": "high agreement or strong geometry"},
        "road_note": "OSM locations are strong; road widths are estimates by highway class.",
    }
    metadata["dataset_id"] = config.get("dataset_id", "main")
    metadata["base_cover_note"] = "base_cover.tif is cover.tif without OSM road codes (water still applied)."
    metadata["fraction_layers"] = fraction_notes
    metadata["run_id"] = new_run_id()
    (truth_path(config, "info.json")).write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved fused rasters and metadata under {truth_path(config, '').parent}")


def make_truth_preview(config):
    cover_path = truth_path(config, "cover.tif")
    conflict_path = truth_path(config, "conflicts.tif")
    if not cover_path.exists():
        raise FileNotFoundError("Run build-truth first")
    with rasterio.open(cover_path) as source:
        cover = source.read(1)
        bounds = source.bounds
    with rasterio.open(conflict_path) as source:
        conflict = source.read(1)
    present = [code for code in TRUTH_CLASSES if code in np.unique(cover)]
    display = np.full(cover.shape, np.nan)
    for index, code in enumerate(present):
        display[cover == code] = index
    cmap = ListedColormap([TRUTH_CLASSES[code][1] for code in present])
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    axes[0].imshow(display, extent=extent, origin="upper", cmap=cmap,
                   norm=BoundaryNorm(np.arange(-0.5, len(present) + 0.5), cmap.N))
    common = [(code, int(np.sum(cover == code))) for code in present]
    common.sort(key=lambda item: item[1], reverse=True)
    handles = [
        plt.Line2D([0], [0], marker="s", linestyle="", color=TRUTH_CLASSES[code][1],
                   label=TRUTH_CLASSES[code][0], markersize=7)
        for code, _ in common[:14]
    ]
    axes[0].legend(handles=handles, loc="lower left", fontsize=7, framealpha=0.9)
    axes[0].set_title("Best current physical-cover estimate")
    conflict_bits = {
        1: "CDL crop / NLCD non-ag",
        2: "NLCD crop / CDL non-crop",
        4: "OSM water / prior non-water",
        8: "OSM road / water or wetland",
    }
    conflict_values = [int(value) for value in np.unique(conflict) if value > 0]
    conflict_display = np.full(conflict.shape, np.nan)
    conflict_colors = plt.cm.magma(np.linspace(0.18, 0.88, max(len(conflict_values), 1)))
    for index, value in enumerate(conflict_values):
        conflict_display[conflict == value] = index
    axes[1].imshow(
        conflict_display, extent=extent, origin="upper",
        cmap=ListedColormap(conflict_colors), interpolation="nearest",
    )
    conflict_handles = []
    for index, value in enumerate(conflict_values):
        labels = [label for bit, label in conflict_bits.items() if value & bit]
        count = int(np.sum(conflict == value))
        conflict_handles.append(
            plt.Line2D(
                [0], [0], marker="s", linestyle="", color=conflict_colors[index],
                label=f"{' + '.join(labels)} ({count:,})", markersize=7,
            )
        )
    axes[1].legend(handles=conflict_handles, loc="lower left", fontsize=7, framealpha=0.9)
    axes[1].set_title(f"Source conflicts — {np.sum(conflict > 0):,} grid cells")
    for ax in axes:
        ax.set_axis_off()
    fig.suptitle("Fort Wayne pollinator landscape — evidence fusion v0")
    output = truth_path(config, "cover_and_conflicts_preview.png")
    fig.savefig(output, dpi=180, bbox_inches="tight")
    print(f"Saved {output}")


def archetype_curves(model, mixture, channels, month_count):
    """Weighted nectar/pollen/night-nectar curves for an archetype mixture."""
    curves = {channel: np.zeros(month_count, dtype=np.float32) for channel in channels}
    for archetype_name, fraction in mixture.items():
        archetype = model["archetypes"][archetype_name]
        nectar = np.asarray(archetype["nectar"], dtype=np.float32)
        pollen = np.asarray(archetype["pollen"], dtype=np.float32)
        curves["nectar"] += fraction * nectar
        curves["pollen"] += fraction * pollen
        curves["night_nectar"] += fraction * nectar * archetype["night_fraction"]
    return curves


def measured_fraction_cube(model, mixtures, settings, cover, base_cover_path, imp_path,
                           canopy_path, channels, month_count):
    """Build the resource cube from per-pixel impervious and tree-canopy fractions.

    Developed cells: ground food = (1 - impervious) x (1 - shading x canopy) x the
    class's lawn/garden mix, plus canopy x the flowering-tree curve. Other
    classes keep their archetype mixture, scaled by (1 - impervious). Cells
    without measured fractions fall back to the fixed class mixture.
    """
    with rasterio.open(base_cover_path) as source:
        base = source.read(1)
    with rasterio.open(imp_path) as source:
        imp = source.read(1)
    with rasterio.open(canopy_path) as source:
        canopy = source.read(1)
    inside = cover != 0
    measured = inside & np.isfinite(imp) & np.isfinite(canopy)
    imp = np.clip(np.nan_to_num(imp), 0, 1)
    canopy = np.clip(np.nan_to_num(canopy), 0, 1)
    developed = {str(code) for code in settings["developed_codes"]}
    ground_names = set(settings["ground_archetypes"])
    shading = settings["canopy_shading_of_ground"]
    tree = archetype_curves(model, {settings["tree_archetype"]: 1.0}, channels, month_count)
    cube = np.zeros((len(channels), month_count, *cover.shape), dtype=np.float32)
    for code_text, mixture in mixtures.items():
        cells = measured & (base == int(code_text))
        if not cells.any():
            continue
        cell_imp = imp[cells]
        cell_canopy = canopy[cells]
        if code_text in developed:
            ground_mix = {name: share for name, share in mixture.items() if name in ground_names}
            total = sum(ground_mix.values())
            ground_mix = {name: share / total for name, share in ground_mix.items()} if total else {}
            ground = archetype_curves(model, ground_mix, channels, month_count)
            ground_share = (1 - cell_imp) * (1 - shading * cell_canopy)
            for index, channel in enumerate(channels):
                cube[index][:, cells] = (
                    ground[channel][:, None] * ground_share[None, :]
                    + tree[channel][:, None] * cell_canopy[None, :]
                )
        else:
            curves = archetype_curves(model, mixture, channels, month_count)
            for index, channel in enumerate(channels):
                cube[index][:, cells] = curves[channel][:, None] * (1 - cell_imp)[None, :]
    # Fallback for cells without measured fractions: fixed mixture of the visible code.
    for code_text, mixture in mixtures.items():
        cells = inside & ~measured & (cover == int(code_text))
        if cells.any():
            curves = archetype_curves(model, mixture, channels, month_count)
            for index, channel in enumerate(channels):
                cube[index][:, cells] = curves[channel][:, None]
    return cube


def foraging_groups(settings):
    """Bee groups with typical foraging distances, from resource_model.json."""
    return [(group["name"], float(group["typical_distance_m"])) for group in settings["foraging_groups"]]


def foraging_access(food, study_mask, distance_m, cell_m):
    """Distance-weighted mean food available to a forager starting at each cell.

    Uses the exponential decay of Lonsdorf et al. (2009) / InVEST Pollination:
    weight = exp(-d / typical distance), truncated at 4 typical distances and
    normalized by the in-study weight so edges are not treated as empty.
    """
    scale = distance_m / cell_m
    radius = int(np.ceil(min(4 * scale, max(food.shape))))
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    distance = np.hypot(yy, xx)
    kernel = np.where(distance <= radius, np.exp(-distance / scale), 0).astype(np.float64)
    mask_float = study_mask.astype(np.float64)
    weighted = fftconvolve(np.where(study_mask, food, 0).astype(np.float64), kernel, mode="same")
    weight = fftconvolve(mask_float, kernel, mode="same")
    access = np.divide(weighted, weight, out=np.zeros_like(weighted), where=weight > 1e-6)
    return np.clip(access, 0, None).astype(np.float32)


def build_resource_preview(config, scenario="base"):
    """Apply provisional archetype curves and plot seasonal resource capacity."""
    cover_path = truth_path(config, "cover.tif")
    if not cover_path.exists():
        raise FileNotFoundError("Run build-truth first")
    model_path = ROOT / "resource_model.json"
    model = load_config(model_path)
    months = model["months"]
    channels = ["nectar", "pollen", "night_nectar"]
    out_dir = resource_dir(config, scenario)
    for name, archetype in model["archetypes"].items():
        for resource in ["nectar", "pollen"]:
            if len(archetype[resource]) != len(months):
                raise ValueError(f"{name}.{resource} must have one value per month")
    mixtures = scenario_mixtures(model, scenario)
    for code, mixture in mixtures.items():
        unknown = set(mixture) - set(model["archetypes"])
        if unknown:
            raise ValueError(f"Truth code {code} uses unknown archetypes: {sorted(unknown)}")
        if not np.isclose(sum(mixture.values()), 1):
            raise ValueError(f"Truth code {code} mixture weights must sum to 1")
    with rasterio.open(cover_path) as source:
        cover = source.read(1)
        profile = source.profile.copy()
        bounds = source.bounds
        cell_area = abs(source.transform.a * source.transform.e)

    cube = np.zeros((len(channels), len(months), *cover.shape), dtype=np.float32)
    curve_by_code = {}
    for code_text, mixture in mixtures.items():
        code = int(code_text)
        curves = {channel: np.zeros(len(months), dtype=np.float32) for channel in channels}
        for archetype_name, fraction in mixture.items():
            archetype = model["archetypes"][archetype_name]
            nectar = np.asarray(archetype["nectar"], dtype=np.float32)
            pollen = np.asarray(archetype["pollen"], dtype=np.float32)
            curves["nectar"] += fraction * nectar
            curves["pollen"] += fraction * pollen
            curves["night_nectar"] += fraction * nectar * archetype["night_fraction"]
        curve_by_code[code] = curves
        mask_values = cover == code
        for channel_index, channel in enumerate(channels):
            cube[channel_index][:, mask_values] = curves[channel][:, None]

    method = "fixed class mixtures"
    fraction_settings = model.get("measured_fraction_model", {})
    base_cover_path = truth_path(config, "base_cover.tif")
    imp_path = truth_path(config, "impervious_fraction.tif")
    canopy_path = truth_path(config, "canopy_fraction.tif")
    if (fraction_settings.get("enabled") and base_cover_path.exists()
            and imp_path.exists() and canopy_path.exists()):
        method = "measured impervious and tree-canopy fractions"
        cube = measured_fraction_cube(
            model, mixtures, fraction_settings, cover, base_cover_path, imp_path,
            canopy_path, channels, len(months),
        )

    cube_path = out_dir / "resource_cube.tif"
    cube_profile = profile.copy()
    cube_profile.update(
        count=len(channels) * len(months), dtype="float32", nodata=0,
        compress="deflate",
    )
    with rasterio.open(cube_path, "w", **cube_profile) as destination:
        band = 1
        for channel_index, channel in enumerate(channels):
            for month_index, month in enumerate(months):
                destination.write(cube[channel_index, month_index], band)
                destination.set_band_description(band, f"{channel}:{month}")
                band += 1

    totals = cube.sum(axis=(2, 3)) * cell_area
    extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    selected_months = [3, 5, 7, 9]  # Apr, Jun, Aug, Oct
    fig, axes = plt.subplots(3, len(selected_months), figsize=(18, 13), constrained_layout=True)
    channel_titles = ["Day nectar", "Day pollen", "Night nectar"]
    channel_cmaps = ["magma", "viridis", "plasma"]
    for row, (channel_title, cmap) in enumerate(zip(channel_titles, channel_cmaps)):
        for column, month_index in enumerate(selected_months):
            vmax = 0.12 if row == 2 else 1
            image = axes[row, column].imshow(
                cube[row, month_index], extent=extent, origin="upper",
                vmin=0, vmax=vmax, cmap=cmap, interpolation="nearest",
            )
            scale_note = " (expanded scale)" if row == 2 else ""
            axes[row, column].set_title(
                f"{channel_title} — {months[month_index]}{scale_note}"
            )
            axes[row, column].set_axis_off()
            fig.colorbar(image, ax=axes[row, column], fraction=0.035, pad=0.01)
    fig.suptitle(
        f"Provisional seasonal floral-resource capacity — {scenario} lawn scenario\n"
        "Relative per-m² scores from editable archetype assumptions; not field measurements"
    )
    seasonal_path = out_dir / "seasons_preview.png"
    fig.savefig(seasonal_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}, constrained_layout=True,
    )
    axes[0].plot(months, totals[0], marker="o", linewidth=2.5, label="Day nectar")
    axes[0].plot(months, totals[1], marker="o", linewidth=2.5, label="Day pollen")
    axes[0].fill_between(months, totals[0], alpha=0.12)
    axes[0].fill_between(months, totals[1], alpha=0.12)
    axes[0].set_ylabel("Relative capacity × mapped area")
    axes[0].set_title(f"Study-area resource calendar — provisional {scenario} lawn scenario")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(
        months, totals[2], marker="o", linewidth=2.5, color="#7b3294",
        label="Night nectar (expanded scale)",
    )
    axes[1].fill_between(months, totals[2], alpha=0.18, color="#7b3294")
    axes[1].set_ylabel("Night capacity")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    curve_path = out_dir / "annual_curve.png"
    fig.savefig(curve_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "status": model["status"],
        "model": model_path.name,
        "lawn_scenario": scenario,
        "method": method,
        "lawn_scenario_settings": lawn_scenario_settings(model, scenario),
        "run_id": new_run_id(),
        "landscape_run_id": (read_info(truth_path(config, "info.json")) or {}).get("run_id"),
        "model_sha256": file_sha256(model_path),
        "survey_sha256": file_sha256(LAWN_SURVEY_PATH) if scenario == "survey" else None,
        "expanded_truth_code_mixtures": mixtures,
        "dataset_id": config.get("dataset_id", "main"),
        "grid_cell_area_m2": cell_area,
        "channels": channels,
        "months": months,
        "band_order": [f"{channel}:{month}" for channel in channels for month in months],
        "totals_relative_capacity_area": {
            channel: {month: float(totals[channel_index, month_index])
                      for month_index, month in enumerate(months)}
            for channel_index, channel in enumerate(channels)
        },
        "unmapped_truth_codes": sorted(
            int(code) for code in np.unique(cover)
            if code != 0 and int(code) not in curve_by_code
        ),
    }
    summary_path = out_dir / "info.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {cube_path}")
    print(f"Saved {seasonal_path}")
    print(f"Saved {curve_path}")
    print(f"Saved {summary_path}")


def build_food_deserts(config, month_name, resource, scenario="base"):
    """Make fixed-threshold food-access and multiscale nearest-patch maps."""
    model, cube_path, food, profile, bounds, transform, study_mask = read_resource_band(
        config, resource, month_name, scenario
    )
    settings = model["food_desert_model"]
    out_dir = analysis_dir(config, "food_deserts", scenario, resource, month_name)

    cell_m = float(np.sqrt(abs(transform.a * transform.e)))
    cell_area = cell_m * cell_m
    if not np.any(study_mask & (food > 0)):
        raise ValueError(f"No modeled {resource} is available in {month_name}")

    access_maps = []
    desert_masks = []
    access_labels = []
    desert_maximum = settings["desert_access_maximum"]
    desert_shares = {}
    groups = foraging_groups(settings)
    for group_name, range_m in groups:
        access = foraging_access(food, study_mask, range_m, cell_m)
        desert = study_mask & (access < desert_maximum)
        access_maps.append(access.astype(np.float32))
        desert_masks.append(desert.astype(np.float32))
        access_labels.append(f"accessible_food_{range_m:g}m")
        desert_shares[f"{range_m:g}m"] = float(desert.sum() / study_mask.sum())

    flowering_cutoff = settings["flowering_cell_minimum"]
    flowering = study_mask & (food >= flowering_cutoff)
    patch_ids, patch_count = label(flowering, structure=np.ones((3, 3), dtype=np.uint8))
    # Patch size as full-strength bloom equivalent in m².
    patch_bloom_m2 = np.bincount(patch_ids.ravel(), weights=food.ravel())[1:] * cell_area

    distance_maps = []
    distance_labels = []
    patch_cutoffs = []
    for minimum_m2 in settings["patch_minimum_bloom_m2"]:
        keep_ids = np.flatnonzero(patch_bloom_m2 >= minimum_m2) + 1
        kept = np.isin(patch_ids, keep_ids)
        if kept.any():
            distance = distance_transform_edt(~kept, sampling=(cell_m, cell_m)).astype(np.float32)
        else:
            distance = np.full(food.shape, np.nan, dtype=np.float32)
        distance[~study_mask] = -9999
        distance_maps.append(distance)
        distance_labels.append(f"distance_to_patch_{minimum_m2:g}m2_bloom")
        patch_cutoffs.append({
            "minimum_bloom_equivalent_m2": minimum_m2,
            "patches_retained": int(keep_ids.size),
        })

    layers = [food] + access_maps + desert_masks + distance_maps
    descriptions = (
        [f"raw_{resource}_{month_name}"] + access_labels
        + [f"desert_below_{desert_maximum:g}_{name}" for name in access_labels]
        + distance_labels
    )
    output_path = out_dir / "all_layers.tif"
    output_profile = profile.copy()
    output_profile.update(count=len(layers), dtype="float32", nodata=-9999, compress="deflate")
    with rasterio.open(output_path, "w", **output_profile) as destination:
        for index, (layer_data, description) in enumerate(zip(layers, descriptions), 1):
            output = layer_data.astype(np.float32, copy=True)
            output[~study_mask] = -9999
            destination.write(output, index)
            destination.set_band_description(index, description)

    # The multiband stack is convenient in GIS software but generic image
    # viewers usually cannot sensibly display layers with such different units.
    # Keep single-band GIS layers and also write ordinary full-resolution PNGs.
    layer_directory = out_dir / "layers"
    layer_directory.mkdir(exist_ok=True)
    layer_profile = output_profile.copy()
    layer_profile.update(count=1)
    layer_paths = []
    for layer_index, (layer_data, description) in enumerate(zip(layers, descriptions)):
        layer_path = layer_directory / f"{description}.tif"
        output = layer_data.astype(np.float32, copy=True)
        output[~study_mask] = -9999
        with rasterio.open(layer_path, "w", **layer_profile) as destination:
            destination.write(output, 1)
            destination.set_band_description(1, description)
        layer_paths.append(str(layer_path.relative_to(ROOT)))
        if description.startswith("desert_"):
            png_values = np.where(layer_data > 0, 1.0, np.nan)
            save_colored_layer_png(
                layer_directory / f"{description}.png", png_values, study_mask,
                cmap="cool",
            )
        else:
            cmap = "magma" if "food" in description else "viridis"
            save_colored_layer_png(
                layer_directory / f"{description}.png", layer_data, study_mask, cmap=cmap
            )

    extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    columns = max(len(access_maps), len(distance_maps))
    fig, axes = plt.subplots(2, columns, figsize=(4.8 * columns, 9), constrained_layout=True)
    access_vmax = max(float(np.nanmax(np.where(study_mask, access_maps[0], np.nan))), desert_maximum * 2)
    for column, (access, (group_name, range_m)) in enumerate(zip(access_maps, groups)):
        display = np.where(study_mask, access, np.nan)
        image = axes[0, column].imshow(
            display, extent=extent, cmap="magma", origin="upper", vmin=0, vmax=access_vmax
        )
        axes[0, column].set_title(
            f"Food reachable by {group_name} (~{range_m:g} m)\n"
            f"desert < {desert_maximum:g} outlined ({desert_shares[f'{range_m:g}m']:.0%} of area)"
        )
        axes[0, column].contour(
            desert_masks[column], levels=[0.5], colors="#46e6ff", linewidths=0.7,
            extent=extent, origin="upper",
        )
        fig.colorbar(image, ax=axes[0, column], fraction=0.04, pad=0.01)
    next_column = len(access_maps)
    if next_column < columns:
        display = np.where(study_mask, food, np.nan)
        image = axes[0, next_column].imshow(
            display, extent=extent, cmap="magma", origin="upper"
        )
        axes[0, next_column].set_title(f"Raw modeled {resource}\n(before accessibility blur)")
        fig.colorbar(image, ax=axes[0, next_column], fraction=0.04, pad=0.01)
        next_column += 1
    for column in range(next_column, columns):
        axes[0, column].set_visible(False)
    for column, (distance, cutoff) in enumerate(zip(distance_maps, patch_cutoffs)):
        display = np.where(study_mask, distance / 1000, np.nan)
        vmax = np.nanpercentile(display, 98)
        image = axes[1, column].imshow(
            display, extent=extent, cmap="viridis", origin="upper", vmin=0, vmax=vmax
        )
        axes[1, column].set_title(
            f"Distance to patch ≥ {cutoff['minimum_bloom_equivalent_m2']:g} m² full bloom\n"
            f"{cutoff['patches_retained']:,} patches retained"
        )
        fig.colorbar(image, ax=axes[1, column], fraction=0.04, pad=0.01, label="km")
    for ax in axes.flat:
        if ax.get_visible():
            ax.set_axis_off()
    fig.suptitle(
        f"{resource.capitalize()} food deserts — {month_name}, {scenario} lawn scenario\n"
        "Fixed thresholds comparable across months and scenarios; not starvation predictions"
    )
    preview_path = out_dir / "preview.png"
    fig.savefig(preview_path, dpi=170, bbox_inches="tight")
    plt.close(fig)

    info = {
        "status": "proof-of-principle fixed-threshold food-desert model",
        "month": month_name,
        "resource": resource,
        "lawn_scenario": scenario,
        "source_cube": cube_path.name,
        "cell_size_m": cell_m,
        "flowering_cell_minimum": flowering_cutoff,
        "flowering_area_share": float(flowering.sum() / study_mask.sum()),
        "connected_patches": int(patch_count),
        "foraging_kernel": "exponential, weight = exp(-distance / typical distance)",
        "foraging_groups": settings["foraging_groups"],
        "desert_access_maximum": desert_maximum,
        "desert_area_share": desert_shares,
        "patch_ladder": patch_cutoffs,
        "bands": descriptions,
        "single_band_layers": layer_paths,
        "png_layers": [
            str((layer_directory / f"{description}.png").relative_to(ROOT))
            for description in descriptions
        ],
    }
    info["resource_run_id"] = (read_info(cube_path.parent / "info.json") or {}).get("run_id")
    info["model_sha256"] = model_sha256()
    info_path = out_dir / "info.json"
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    print(f"Saved {output_path}")
    print(f"Saved {len(layer_paths)} individual GeoTIFF and PNG layers under {layer_directory}")
    print(f"Saved {preview_path}")
    print(f"Saved {info_path}")


def build_food_connectivity(config, month_name, resource, scenario="base"):
    """Connect substantial food patches across a ladder of tolerated gaps."""
    model, cube_path, food, profile, bounds, transform, study_mask = read_resource_band(
        config, resource, month_name, scenario
    )
    settings = model["food_desert_model"]
    out_dir = analysis_dir(config, "connectivity", scenario, resource, month_name)

    cell_m = float(np.sqrt(abs(transform.a * transform.e)))
    flowering_cutoff = settings["flowering_cell_minimum"]
    flowering = study_mask & (food >= flowering_cutoff)
    patch_ids, patch_count = label(flowering, structure=np.ones((3, 3), dtype=np.uint8))
    patch_bloom_m2 = np.bincount(patch_ids.ravel(), weights=food.ravel())[1:] * cell_m * cell_m
    patch_minimum_m2 = settings["connectivity_patch_minimum_bloom_m2"]
    keep_ids = np.flatnonzero(patch_bloom_m2 >= patch_minimum_m2) + 1
    substantial = np.isin(patch_ids, keep_ids)
    if not substantial.any():
        raise ValueError(
            f"No food patch reaches {patch_minimum_m2:g} m² bloom equivalent "
            f"for {resource} in {month_name} ({scenario} scenario)"
        )

    # Erosion turns broad food regions into cores and removes narrow necks.
    # The original mask remains available as corridor/context rather than being
    # silently treated as part of a core island.
    core_erosion_m = settings["core_erosion_m"]
    core_iterations = max(1, int(np.ceil(core_erosion_m / cell_m)))
    eroded = binary_erosion(substantial, structure=np.ones((3, 3)), iterations=core_iterations)
    provisional_cores, provisional_count = label(
        eroded, structure=np.ones((3, 3), dtype=np.uint8)
    )
    provisional_sizes = np.bincount(provisional_cores.ravel())
    minimum_core_cells = max(
        1, int(np.ceil(settings["minimum_core_area_m2"] / (cell_m * cell_m)))
    )
    eroded &= provisional_sizes[provisional_cores] >= minimum_core_cells
    core_ids, core_count = label(eroded, structure=np.ones((3, 3), dtype=np.uint8))
    core_food = np.bincount(core_ids.ravel(), weights=food.ravel(), minlength=core_count + 1)

    gap_maps = []
    expanded_maps = []
    summaries = []
    structure = np.ones((3, 3), dtype=np.uint8)
    for gap_m in settings["connectivity_gaps_m"]:
        # Expanding each patch by half the tolerated gap joins patches whose
        # nearest edges are approximately gap_m apart.
        radius_cells = int(np.ceil((gap_m / 2) / cell_m))
        expanded = binary_dilation(substantial, structure=structure, iterations=radius_cells)
        expanded &= study_mask
        network_ids, network_count = label(expanded, structure=structure)
        source_networks = np.where(substantial, network_ids, 0).astype(np.float32)
        network_food = np.bincount(
            network_ids[substantial], weights=food[substantial], minlength=network_count + 1
        )[1:]
        rank_order = np.argsort(network_food)[::-1]
        rank_by_id = np.zeros(network_count + 1, dtype=np.int32)
        rank_by_id[rank_order + 1] = np.arange(1, network_count + 1)
        source_networks = np.where(
            substantial, rank_by_id[network_ids], 0
        ).astype(np.float32)
        total_food = network_food.sum()
        largest_share = float(network_food.max() / total_food) if total_food else 0
        gap_maps.append(source_networks)
        expanded_maps.append(expanded)
        summaries.append({
            "maximum_gap_m": gap_m,
            "network_count": int(network_count),
            "largest_network_resource_share": largest_share,
        })

    bridge_base_gap = settings["bridge_base_gap_m"]
    bridge_radius_m = settings["bridge_search_radius_m"]
    radius_cells = int(np.ceil((bridge_base_gap / 2) / cell_m))
    base_expanded = binary_dilation(substantial, structure=structure, iterations=radius_cells)
    base_expanded &= study_mask
    base_networks, base_count = label(base_expanded, structure=structure)

    # Assign each core to the gap-connected network containing it. Within a
    # network, attach smaller islands to the best larger candidate. Actual food
    # corridors outrank open gaps; broader surviving corridors outrank thinner
    # ones. Shade differences increase as that connection weakens.
    core_network = np.zeros(core_count + 1, dtype=np.int32)
    for core_id in range(1, core_count + 1):
        values = base_networks[core_ids == core_id]
        values = values[values > 0]
        if values.size:
            core_network[core_id] = np.bincount(values).argmax()
    erosion_labels = []
    for erosion_cells in range(core_iterations + 1):
        mask_at_width = substantial if erosion_cells == 0 else binary_erosion(
            substantial, structure=structure, iterations=erosion_cells
        )
        erosion_labels.append(label(mask_at_width, structure=structure)[0])
    core_gap_distances = np.full((core_count + 1, core_count + 1), np.inf)
    for parent_id in range(1, core_count + 1):
        distance_to_parent = distance_transform_edt(
            core_ids != parent_id, sampling=(cell_m, cell_m)
        )
        for island_id in range(1, core_count + 1):
            if island_id != parent_id:
                core_gap_distances[island_id, parent_id] = float(
                    distance_to_parent[core_ids == island_id].min()
                )
    island_shades = {}
    island_connections = []
    for network_id in range(1, base_count + 1):
        islands = np.flatnonzero(core_network == network_id)
        islands = islands[islands > 0]
        islands = islands[np.argsort(core_food[islands])[::-1]]
        if not islands.size:
            continue
        island_shades[int(islands[0])] = (network_id, 0.0)
        larger = [int(islands[0])]
        for order, island_id in enumerate(islands[1:], 1):
            best_parent = larger[0]
            best_width = -1.0
            best_gap = np.inf
            island_mask = core_ids == island_id
            for parent_id in larger:
                parent_mask = core_ids == parent_id
                corridor_width = 0.0
                for erosion_cells, labels_at_width in enumerate(erosion_labels):
                    a = labels_at_width[island_mask]
                    b = labels_at_width[parent_mask]
                    a = a[a > 0]
                    b = b[b > 0]
                    if a.size and b.size and np.intersect1d(a, b).size:
                        corridor_width = 2 * erosion_cells * cell_m
                gap = core_gap_distances[island_id, parent_id]
                if corridor_width > best_width or (corridor_width == best_width and gap < best_gap):
                    best_parent, best_width, best_gap = parent_id, corridor_width, gap
            weakness = 1 - min(best_width / max(2 * core_erosion_m, cell_m), 1)
            if best_width == 0:
                weakness = min(1.0, 0.55 + best_gap / max(2 * bridge_radius_m, cell_m) * 0.45)
            direction = 1 if order % 2 else -1
            shade = direction * (0.16 + 0.52 * weakness)
            island_shades[int(island_id)] = (network_id, float(shade))
            island_connections.append({
                "island": int(island_id), "parent": int(best_parent),
                "network": int(network_id), "corridor_width_m": float(best_width),
                "core_gap_m": best_gap, "shade": float(shade),
            })
            larger.append(int(island_id))
    bridge_count = np.zeros(food.shape, dtype=np.uint16)
    bridge_radius_cells = int(np.ceil(bridge_radius_m / cell_m))
    for network_id in range(1, base_count + 1):
        near_network = binary_dilation(
            base_networks == network_id,
            structure=structure,
            iterations=bridge_radius_cells,
        )
        bridge_count += near_network
    bridge_opportunity = (
        study_mask & ~base_expanded & (bridge_count >= 2)
    ).astype(np.float32)

    island_rgba = core_island_rgba(core_ids, base_networks, island_shades, base_count)
    corridor_mask = substantial & (core_ids == 0)

    layers = gap_maps + [bridge_opportunity]
    descriptions = [
        f"food_networks_gap_{gap_m:g}m" for gap_m in settings["connectivity_gaps_m"]
    ] + [f"bridge_opportunities_{bridge_base_gap:g}m_base_{bridge_radius_m:g}m_search"]
    output_path = out_dir / "all_layers.tif"
    output_profile = profile.copy()
    output_profile.update(count=len(layers), dtype="float32", nodata=-9999, compress="deflate")
    with rasterio.open(output_path, "w", **output_profile) as destination:
        for index, (layer_data, description) in enumerate(zip(layers, descriptions), 1):
            output = layer_data.astype(np.float32, copy=True)
            output[~study_mask] = -9999
            destination.write(output, index)
            destination.set_band_description(index, description)

    layer_directory = out_dir / "layers"
    layer_directory.mkdir(exist_ok=True)
    layer_profile = output_profile.copy()
    layer_profile.update(count=1)
    for layer_index, (layer_data, description) in enumerate(zip(layers, descriptions)):
        output = layer_data.astype(np.float32, copy=True)
        output[~study_mask] = -9999
        with rasterio.open(layer_directory / f"{description}.tif", "w", **layer_profile) as destination:
            destination.write(output, 1)
            destination.set_band_description(1, description)
        if description.startswith("food_networks_"):
            save_food_network_png(
                layer_directory / f"{description}.png", layer_data, study_mask,
                summaries[layer_index]["network_count"],
            )
        else:
            png_values = np.where(layer_data > 0, 1.0, np.nan)
            save_colored_layer_png(
                layer_directory / f"{description}.png", png_values, study_mask,
                cmap="cool",
            )
    island_png_path = layer_directory / (
        f"core_islands_{core_erosion_m:g}m_erosion_in_{bridge_base_gap:g}m_networks.png"
    )
    corridor_context = np.zeros((*food.shape, 4), dtype=np.float32)
    corridor_context[corridor_mask] = [0.55, 0.55, 0.55, 0.8]
    corridor_context[core_ids > 0] = island_rgba[core_ids > 0]
    plt.imsave(island_png_path, corridor_context)

    extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
    columns = len(gap_maps)
    fig, axes = plt.subplots(2, columns, figsize=(5.2 * columns, 11.5))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.035, top=0.88, hspace=0.32, wspace=0.08)
    for column, (network_map, summary) in enumerate(zip(gap_maps, summaries)):
        count = summary["network_count"]
        colors = np.vstack(([0, 0, 0, 0], food_network_colors(count)))
        display = np.ma.masked_where(network_map == 0, network_map)
        axes[0, column].imshow(
            np.where(study_mask, food, np.nan), extent=extent, cmap="Greys", origin="upper",
            alpha=0.22,
        )
        axes[0, column].imshow(
            display, extent=extent, cmap=ListedColormap(colors),
            norm=BoundaryNorm(np.arange(-0.5, count + 1.5), len(colors)), origin="upper",
            interpolation="nearest",
        )
        axes[0, column].set_title(
            f"Cross gaps ≤ {summary['maximum_gap_m']:g} m\n"
            f"{count:,} networks · largest has {summary['largest_network_resource_share']:.0%} of food"
        )

    access = foraging_access(food, study_mask, foraging_groups(settings)[0][1], cell_m)
    for column, (expanded, summary) in enumerate(zip(expanded_maps, summaries)):
        axes[1, column].imshow(
            np.where(study_mask, access, np.nan), extent=extent, cmap="magma", origin="upper"
        )
        axes[1, column].contour(
            expanded, levels=[0.5], colors="white", linewidths=0.45,
            extent=extent, origin="upper",
        )
        axes[1, column].contour(
            bridge_opportunity, levels=[0.5], colors="#33eeff", linewidths=0.8,
            extent=extent, origin="upper",
        )
        axes[1, column].set_title(
            f"{summary['maximum_gap_m']:g} m neighborhood edges in white\n"
            f"bridge opportunities in cyan"
        )
    for ax in axes.flat:
        ax.set_axis_off()
    fig.suptitle(
        f"Food-neighborhood connectivity — {resource}, {month_name}, {scenario} lawn scenario\n"
        f"Patches ≥ {patch_minimum_m2:g} m² full-bloom equivalent; gap tolerance is exploratory"
    )
    preview_path = out_dir / "preview.png"
    fig.savefig(preview_path, dpi=170, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 9), constrained_layout=True)
    ax.imshow(np.where(study_mask, food, np.nan), extent=extent, cmap="Greys", origin="upper", alpha=0.16)
    corridor_display = np.zeros((*food.shape, 4), dtype=np.float32)
    corridor_display[corridor_mask] = [0.42, 0.42, 0.42, 0.65]
    corridor_display[core_ids > 0] = island_rgba[core_ids > 0]
    ax.imshow(corridor_display, extent=extent, origin="upper", interpolation="nearest")
    ax.set_title(
        f"Core food islands within {bridge_base_gap:g} m networks — {resource}, {month_name}\n"
        f"{core_erosion_m:g} m erosion; grey is narrow food corridor, related colors share a network"
    )
    ax.set_axis_off()
    core_preview_path = out_dir / "core_islands_preview.png"
    fig.savefig(core_preview_path, dpi=190, bbox_inches="tight")
    plt.close(fig)

    info = {
        "status": "proof-of-principle food-network percolation model",
        "month": month_name,
        "resource": resource,
        "lawn_scenario": scenario,
        "flowering_cell_minimum": flowering_cutoff,
        "connectivity_patch_minimum_bloom_m2": patch_minimum_m2,
        "source_patch_count": int(patch_count),
        "substantial_patch_count": int(keep_ids.size),
        "core_islands": {
            "erosion_m": core_erosion_m,
            "minimum_area_m2": settings["minimum_core_area_m2"],
            "count": int(core_count),
            "network_gap_m": bridge_base_gap,
            "connections": island_connections,
            "png": str(island_png_path.relative_to(ROOT)),
        },
        "network_ladder": summaries,
        "bridge_definition": {
            "base_gap_m": bridge_base_gap,
            "search_radius_m": bridge_radius_m,
            "candidate_cells": int(bridge_opportunity.sum()),
        },
        "bands": descriptions,
        "png_layers": [
            str((layer_directory / f"{description}.png").relative_to(ROOT))
            for description in descriptions
        ],
    }
    info["resource_run_id"] = (read_info(cube_path.parent / "info.json") or {}).get("run_id")
    info["model_sha256"] = model_sha256()
    info_path = out_dir / "info.json"
    info_path.write_text(json.dumps(info, indent=2) + "\n")
    print(f"Saved {output_path}")
    print(f"Saved {len(layers)} individual GeoTIFF and PNG layers under {layer_directory}")
    print(f"Saved {preview_path}")
    print(f"Saved {core_preview_path}")
    print(f"Saved {info_path}")


def point_foraging_access(stack, study_mask, row, col, distance_m, cell_m):
    """foraging_access() evaluated at one cell for every band of a (bands, H, W) stack."""
    yy, xx = np.indices(study_mask.shape)
    distance = np.hypot(yy - row, xx - col) * cell_m
    kernel = np.where(study_mask & (distance <= 4 * distance_m), np.exp(-distance / distance_m), 0)
    total = kernel.sum()
    return (stack * kernel[None]).reshape(stack.shape[0], -1).sum(axis=1) / total


def month_span(names, months):
    """Compress ['Jun', 'Jul', 'Aug', 'Oct'] into 'Jun–Aug, Oct'."""
    if not names:
        return "none"
    indices = sorted(months.index(name) for name in names)
    runs, start, previous = [], indices[0], indices[0]
    for index in indices[1:] + [None]:
        if index is not None and index == previous + 1:
            previous = index
            continue
        runs.append(months[start] if start == previous else f"{months[start]}–{months[previous]}")
        if index is not None:
            start = previous = index
    return ", ".join(runs)


def site_kernel(study_mask, row, col, distance_m, cell_m):
    """Normalized exponential foraging kernel centred on one cell."""
    yy, xx = np.indices(study_mask.shape)
    distance = np.hypot(yy - row, xx - col) * cell_m
    kernel = np.where(study_mask & (distance <= 4 * distance_m), np.exp(-distance / distance_m), 0.0)
    return kernel / kernel.sum()


def planting_impact(model, study_mask, base_cover, row, col, cell_m, distance_m, baseline,
                    bed_place="in your yard"):
    """Food reachable from the site if pollinator beds replace some lawn.

    baseline: {"nectar": [12], "pollen": [12]} at the site for one bee group.
    Returns {option label: limiting-food list (12 months)}.
    """
    ideas = model["planting_ideas"]
    kernel = site_kernel(study_mask, row, col, distance_m, cell_m)
    cell_area = cell_m * cell_m
    planted = model["archetypes"][ideas["planted_archetype"]]
    replaced = model["archetypes"][ideas["replaced_archetype"]]
    gain = {channel: np.asarray(planted[channel], float) - np.asarray(replaced[channel], float)
            for channel in ("nectar", "pollen")}
    residential = np.isin(base_cover, ideas["residential_codes"]) & study_mask
    nearby_weight = float(kernel[residential].sum())
    bed = ideas["bed_area_m2"]
    lot = ideas["typical_lot_m2"]
    options = {
        f"one {bed:g} m² bed {bed_place}": kernel[row, col] * bed / cell_area,
        f"1 in 10 nearby yards add a {bed:g} m² bed": nearby_weight * 0.1 * bed / lot,
        f"every nearby yard adds a {bed:g} m² bed": nearby_weight * 1.0 * bed / lot,
    }
    results = {}
    for label, weight in options.items():
        nectar = np.asarray(baseline["nectar"]) + weight * gain["nectar"]
        pollen = np.asarray(baseline["pollen"]) + weight * gain["pollen"]
        results[label] = np.minimum(nectar, pollen).tolist()
    return results


def assumption_sensitivity(config, model, scenario, study_mask, row, col, cell_m, groups,
                           months_of_interest):
    """Re-run the home estimate while varying one assumption at a time.

    Returns {assumption: {"low": {month: multiple}, "high": {...}, "labels": (lo, hi)}}
    plus the baseline, all as multiples of the desert line for the smallest bee group.
    """
    import copy

    line = model["food_desert_model"]["desert_access_maximum"]
    month_index = [model["months"].index(m) for m in months_of_interest]
    with rasterio.open(truth_path(config, "cover.tif")) as source:
        cover = source.read(1)
    paths = [truth_path(config, name) for name in
             ("base_cover.tif", "impervious_fraction.tif", "canopy_fraction.tif")]
    if not all(path.exists() for path in paths):
        return None
    small_name, small_m = groups[0]

    def estimate(variant_model, variant_scenario=scenario, distance_m=small_m):
        mixtures = scenario_mixtures(variant_model, variant_scenario)
        cube = measured_fraction_cube(
            variant_model, mixtures, variant_model["measured_fraction_model"], cover,
            *paths, ["nectar", "pollen", "night_nectar"], 12,
        )
        kernel = site_kernel(study_mask, row, col, distance_m, cell_m)
        nectar = (cube[0] * kernel).sum(axis=(1, 2))
        pollen = (cube[1] * kernel).sum(axis=(1, 2))
        limiting = np.minimum(nectar, pollen)
        return {months_of_interest[i]: float(limiting[m] / line) for i, m in enumerate(month_index)}

    def scaled(archetype, factor):
        variant = copy.deepcopy(model)
        for channel in ("nectar", "pollen"):
            variant["archetypes"][archetype][channel] = [
                v * factor for v in variant["archetypes"][archetype][channel]
            ]
        return variant

    def with_setting(key, value):
        variant = copy.deepcopy(model)
        variant["measured_fraction_model"][key] = value
        return variant

    baseline = estimate(model)
    tests = {
        "How lawns are kept (low vs high scenario)": (
            estimate(model, "low"), estimate(model, "high"), ("tidy", "weedy")),
        "Flowers on slightly weedy lawns (±40%)": (
            estimate(scaled("lawn_slightly_weedy", 0.6)), estimate(scaled("lawn_slightly_weedy", 1.4)),
            ("−40%", "+40%")),
        "Flowers in garden beds (±40%)": (
            estimate(scaled("garden_typical", 0.6)), estimate(scaled("garden_typical", 1.4)),
            ("−40%", "+40%")),
        "Flowers on street/yard trees (±40%)": (
            estimate(scaled("urban_tree", 0.6)), estimate(scaled("urban_tree", 1.4)), ("−40%", "+40%")),
        "Shade under trees (none vs total)": (
            estimate(with_setting("canopy_shading_of_ground", 1.0)),
            estimate(with_setting("canopy_shading_of_ground", 0.0)), ("total", "none")),
        f"{small_name.capitalize()} range (150 vs 400 m)": (
            estimate(model, distance_m=150), estimate(model, distance_m=400), ("150 m", "400 m")),
    }
    results = {}
    for name, (low, high, labels) in tests.items():
        results[name] = {"low": low, "high": high, "labels": labels}
    return {"group": small_name, "scenario": scenario, "baseline": baseline, "tests": results}


def plot_planting_and_sensitivity(path, months, line, groups, primary, food_primary, planting,
                                  sensitivity, site="home"):
    """Two-panel figure: 'what would help' and 'which assumption matters most'."""
    panels = 2 if sensitivity else 1
    fig, axes = plt.subplots(1, panels, figsize=(8.5 * panels, 6.2),
                             gridspec_kw={"width_ratios": [1.1, 1][:panels]})
    axes = np.atleast_1d(axes)
    ax = axes[0]
    season = list(range(months.index("Mar"), months.index("Oct") + 1))
    x = np.arange(len(season))
    small_name, small_m = groups[0]
    base_values = np.asarray(food_primary[small_name]["limiting"])[season] / line
    ax.plot(x, base_values, color="#555555", lw=2.6, marker="o", label=f"today ({primary} scenario)")
    styles = ["#a6dba0", "#5aae61", "#1b7837"]
    for (label, values), color in zip(planting.items(), styles):
        ax.plot(x, np.asarray(values)[season] / line, color=color, lw=2, marker="o", ms=4, label=label)
    ax.axhspan(0, 1, color="#d6604d", alpha=0.10)
    ax.axhline(1, color="#b2182b", lw=1.2)
    ax.set_xticks(x, [months[m] for m in season])
    ax.set_ylim(bottom=0)
    ax.set_ylabel(f"food reachable by {small_name}\n(× food-desert line)")
    ax.set_title("What would help? Replacing a little lawn with\n"
                 "a season-long pollinator bed (early bulbs → late asters)", fontsize=12)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="upper right")
    if sensitivity:
        ax = axes[1]
        tests = sensitivity["tests"]
        names = list(tests)
        focus = list(sensitivity["baseline"])
        order = sorted(names, key=lambda n: max(abs(tests[n]["high"][m] - tests[n]["low"][m])
                                               for m in focus))
        y = np.arange(len(order))
        colors = {focus[0]: "#2166ac", focus[-1]: "#b35806"}
        height = 0.36
        for offset, month in zip([-height / 2, height / 2], focus):
            base = sensitivity["baseline"][month]
            for index, name in enumerate(order):
                low = tests[name]["low"][month]
                high = tests[name]["high"][month]
                ax.barh(index + offset, high - low, left=min(low, high), height=height,
                        color=colors.get(month, "#888888"), alpha=0.85,
                        label=month if index == 0 else None)
            ax.axvline(base, color=colors.get(month, "#888888"), ls=":", lw=1.2)
        for index, name in enumerate(order):
            low_label, high_label = tests[name]["labels"]
            ax.annotate(f"{low_label} ↔ {high_label}", (1.0, index), xycoords=("axes fraction", "data"),
                        xytext=(4, 0), textcoords="offset points", va="center", fontsize=8,
                        color="#444444")
        ax.axvline(1, color="#b2182b", lw=1.2)
        ax.set_yticks(y, order, fontsize=9)
        ax.set_xlabel(f"{sensitivity['group']} food at {site} (× food-desert line)")
        ax.set_title("Which assumption matters most?\n"
                     "bar = range when one guess is changed (dotted = current estimate)", fontsize=12)
        ax.set_xlim(left=0)
        ax.legend(title="month", fontsize=9, loc="lower right")
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=125, bbox_inches="tight")
    plt.close(fig)


def build_site_report(config, scenarios=("low", "base", "high", "survey"), map_month="Jun",
                      map_resource="nectar"):
    """Plain-language food and barrier summary around the study-area centre.

    Uses already-built resource cubes, food-desert layers and connectivity layers.
    Writes outputs/<area>/report/{site_report.md, food_calendar.png,
    food_map.png, site_report.json}.
    """
    site = config.get("site_label", "home")
    bed_place = config.get("site_bed_label", "in your yard")
    model = load_config(ROOT / "resource_model.json")
    settings = model["food_desert_model"]
    months = model["months"]
    groups = foraging_groups(settings)
    line = settings["desert_access_maximum"]
    with rasterio.open(truth_path(config, "cover.tif")) as source:
        cover = source.read(1)
        transform = source.transform
    study_mask = cover != 0
    cell_m = float(np.sqrt(abs(transform.a * transform.e)))
    lon, lat = config["center"]["longitude"], config["center"]["latitude"]
    x, y = Transformer.from_crs(4326, 5070, always_xy=True).transform(lon, lat)
    row, col = rasterio.transform.rowcol(transform, x, y)
    edge_m = float(distance_transform_edt(study_mask)[row, col] * cell_m)
    yy, xx = np.indices(cover.shape)
    centre_distance = np.hypot(yy - row, xx - col) * cell_m

    # --- Surroundings: land cover (without painted road bands) + measured fractions.
    base_cover_path = truth_path(config, "base_cover.tif")
    land = cover
    if base_cover_path.exists():
        with rasterio.open(base_cover_path) as source:
            land = source.read(1)
    fractions = {}
    for kind in ("impervious", "canopy"):
        path = truth_path(config, f"{kind}_fraction.tif")
        if path.exists():
            with rasterio.open(path) as source:
                fractions[kind] = source.read(1)
    surroundings = {}
    for _, distance_m in groups:
        inside = study_mask & (centre_distance <= distance_m)
        codes, counts = np.unique(land[inside], return_counts=True)
        shares = {}
        for code, count in zip(codes, counts):
            name = TRUTH_CLASSES.get(int(code), (str(code),))[0]
            shares[name] = shares.get(name, 0) + float(count / inside.sum())
        entry = {"cover": dict(sorted(shares.items(), key=lambda item: -item[1]))}
        for kind, values in fractions.items():
            entry[f"{kind}_mean"] = float(np.nanmean(values[inside]))
        surroundings[f"{distance_m:g}m"] = entry

    # --- Food reachable from the site for every group, month and scenario.
    available = [s for s in scenarios if (resource_dir(config, s) / "resource_cube.tif").exists()]
    if not available:
        raise FileNotFoundError("Run build-resources for at least one scenario first")
    # Refuse to mix outputs from different runs (e.g. a stale cube next to a rebuilt landscape).
    analysis_infos = {}
    for scenario in available:
        for kind in ("food_deserts", "connectivity"):
            for analysis in sorted(p for p in area_dir(config, kind, scenario).glob("*_*") if p.is_dir()):
                analysis_infos[f"{kind}/{scenario}/{analysis.name}"] = (
                    scenario, read_info(analysis / "info.json"))
    survey_hash = file_sha256(LAWN_SURVEY_PATH) if LAWN_SURVEY_PATH.exists() else None
    problems = run_consistency_problems(
        read_info(truth_path(config, "info.json")),
        {s: read_info(resource_dir(config, s) / "info.json") for s in available},
        analysis_infos, model_sha256(), survey_hash,
    )
    if problems:
        raise ValueError("Outputs come from different runs; rebuild before reporting:\n  - "
                         + "\n  - ".join(problems))
    food = {}  # food[scenario][group] = {"nectar": [...], "pollen": [...], "limiting": [...]}
    area_limiting = {}
    for scenario in available:
        check_grid(resource_dir(config, scenario) / "resource_cube.tif", transform, cover.shape)
        with rasterio.open(resource_dir(config, scenario) / "resource_cube.tif") as source:
            cube = source.read(list(range(1, 25)))  # day nectar + day pollen
        cube = np.where(study_mask[None], cube, 0)
        area_mean = cube[:, study_mask].mean(axis=1)
        area_limiting[scenario] = np.minimum(area_mean[:12], area_mean[12:24]).tolist()
        food[scenario] = {}
        for name, distance_m in groups:
            values = point_foraging_access(cube, study_mask, row, col, distance_m, cell_m)
            nectar, pollen = values[:12].tolist(), values[12:24].tolist()
            food[scenario][name] = {
                "nectar": nectar, "pollen": pollen,
                "limiting": [min(a, b) for a, b in zip(nectar, pollen)],
            }
    season = list(range(months.index("Mar"), months.index("Oct") + 1))
    low_s = "low" if "low" in available else available[0]
    high_s = "high" if "high" in available else available[-1]
    # The headline estimate: the walk survey when one has been built, else base.
    base_s = ("survey" if "survey" in available
              else "base" if "base" in available else available[len(available) // 2])
    # Agreement is judged across every scenario in the report, not just low/high:
    # a walk survey can fall outside the guessed range.
    runs = ", ".join(available)
    # Months when even the best scenario's area-wide average is below the line:
    # scarcity is the season itself, not this neighbourhood.
    season_edge = [m for m in season if max(area_limiting[s][m] for s in available) < line]
    status = {}
    for name, _ in groups:
        by_scenario = {s: [food[s][name]["limiting"][m] for m in season] for s in available}
        status[name] = classify_agreement(by_scenario, line)

    # --- Nearest concentrated food patches (from connectivity layers).
    patches = {}
    for scenario in available:
        patches[scenario] = {}
        root = area_dir(config, "connectivity", scenario)
        for analysis in sorted(path for path in root.glob("*_*") if path.is_dir()):
            resource, month = analysis.name.rsplit("_", 1)
            nets = {}
            for gap_m in settings["connectivity_gaps_m"]:
                path = analysis / "layers" / f"food_networks_gap_{gap_m:g}m.tif"
                if not path.exists():
                    continue
                check_grid(path, transform, cover.shape)
                with rasterio.open(path) as source:
                    net = source.read(1)
                is_patch = net > 0
                if not is_patch.any():
                    continue
                gap, (near_r, near_c) = distance_transform_edt(~is_patch, return_indices=True)
                nearest_id = net[near_r[row, col], near_c[row, col]]
                nets[gap_m] = {
                    "nearest_patch_m": float(gap[row, col] * cell_m),
                    "linked_share": float((net == nearest_id).sum() / is_patch.sum()),
                }
            if nets:
                patches[scenario][f"{resource} {month.capitalize()}"] = nets

    major_roads = []
    roads_path = osm_path(config, "roads")
    if roads_path.exists():
        roads = gpd.read_file(roads_path).to_crs("EPSG:5070")
        highway = roads["tags"].apply(lambda tags: parse_tags(tags).get("highway"))
        widths = {"motorway": 1.8, "trunk": 1.8, "primary": 1.3, "secondary": 1.0}
        for geometry, kind in zip(roads.geometry, highway):
            if kind in widths and geometry is not None:
                for part in getattr(geometry, "geoms", [geometry]):
                    xs, ys = np.asarray(part.coords).T[:2]
                    major_roads.append((((xs - transform.c) / transform.a,
                                         (ys - transform.f) / transform.e), widths[kind]))

    report_dir = area_dir(config, "report")
    for stale in ("site_report.png",):
        (report_dir / stale).unlink(missing_ok=True)
    status_colors = {"enough": "#5aae61", "depends": "#f6d55c", "desert": "#d6604d"}
    status_text = {
        "enough": f"enough food in every scenario ({runs})",
        "depends": "depends on how lawns and gardens are kept",
        "desert": f"food desert in every scenario ({runs})",
    }

    # --- Figure 1: food calendar + season curves.
    fig = plt.figure(figsize=(15, 8.6))
    grid = fig.add_gridspec(2, 1, height_ratios=[1, 1.45], hspace=0.38)
    ax = fig.add_subplot(grid[0])
    for r, (name, distance_m) in enumerate(groups):
        for c, m in enumerate(season):
            state = status[name][c]
            ax.add_patch(plt.Rectangle((c, r), 0.96, 0.92, color=status_colors[state]))
            ratio = food[base_s][name]["limiting"][m] / line
            ax.text(c + 0.48, r + 0.46, f"{ratio:.1f}×", ha="center", va="center", fontsize=11,
                    color="black" if state != "desert" else "white")
    ax.set_xlim(0, len(season))
    ax.set_ylim(len(groups), 0)
    ax.set_xticks(np.arange(len(season)) + 0.48,
                  [months[m] + ("*" if m in season_edge else "") for m in season], fontsize=11)
    ax.set_yticks(np.arange(len(groups)) + 0.46,
                  [f"{name}\n(~{distance_m:g} m from nest)" for name, distance_m in groups], fontsize=10)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(
        f"Food calendar for bees living at {site} — is there enough to eat?\n"
        f"number = {base_s}-scenario food as a multiple of the food-desert line "
        "(the scarcer of nectar and pollen)",
        fontsize=12,
    )
    handles = [plt.Rectangle((0, 0), 1, 1, color=status_colors[k]) for k in status_colors]
    ax.legend(handles, [status_text[k] for k in status_colors], loc="upper center",
              bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=10)

    ax = fig.add_subplot(grid[1])
    group_colors = ["#1b7837", "#2166ac", "#b35806"]
    x_months = np.arange(12)
    for (name, distance_m), color in zip(groups, group_colors):
        spread = np.asarray([food[s][name]["limiting"] for s in available]) / line
        lows, highs = spread.min(axis=0), spread.max(axis=0)
        bases = np.asarray(food[base_s][name]["limiting"]) / line
        ax.fill_between(x_months, lows, highs, color=color, alpha=0.13)
        ax.plot(x_months, bases, color=color, lw=2.4, marker="o", ms=4,
                label=f"{name} (~{distance_m:g} m)")
    ax.axhspan(0, 1, color="#d6604d", alpha=0.10)
    ax.axhline(1, color="#b2182b", lw=1.2)
    ax.text(0.15, 1.05, "food-desert line", color="#b2182b", fontsize=10)
    ax.set_xticks(x_months, months)
    ax.set_xlim(-0.3, 11.3)
    ax.set_ylim(bottom=0)
    ax.set_ylabel(f"food reachable from {site}\n(× food-desert line)")
    ax.set_title(f"Through the year: line = {base_s} scenario, shading = range across {runs}",
                 fontsize=12)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=10)
    footnote = (
        "Provisional model from land cover, measured paving and tree canopy, and assumed flower "
        "curves. Trust the pattern and the scenario spread more than exact values."
    )
    if season_edge:
        footnote = ("* Month marked with a star: scarce across the whole study area — the season, "
                    "not the neighbourhood.\n" + footnote)
    fig.text(0.5, 0.0, footnote, ha="center", va="top", fontsize=9, color="#444444")
    calendar_path = report_dir / "food_calendar.png"
    fig.savefig(calendar_path, dpi=130, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: where the food is, for small bees, in each scenario.
    small_name, small_m = groups[0]
    map_scenarios = [s for s in dict.fromkeys((low_s, base_s, high_s)) if s in available]
    levels = np.array([0, 0.5, 1, 1.5, 2, 3, 100]) * line
    level_colors = ["#b2182b", "#f4a582", "#d9f0d3", "#a6dba0", "#5aae61", "#1b7837"]
    level_labels = ["< ½×  severe desert", "½–1×  food desert", "1–1.5×  thin", "1.5–2×  fair",
                    "2–3×  good", "> 3×  rich"]
    fig, axes = plt.subplots(1, len(map_scenarios), figsize=(6.2 * len(map_scenarios), 7.4))
    axes = np.atleast_1d(axes)
    theta = np.linspace(0, 2 * np.pi, 240)
    for ax, scenario in zip(axes, map_scenarios):
        desert_dir = analysis_dir(config, "food_deserts", scenario, map_resource, map_month)
        access_path = desert_dir / "layers" / f"accessible_food_{small_m:g}m.tif"
        check_grid(access_path, transform, cover.shape)
        with rasterio.open(access_path) as source:
            access = source.read(1)
        net_path = (analysis_dir(config, "connectivity", scenario, map_resource, map_month)
                    / "layers" / f"food_networks_gap_{settings['connectivity_gaps_m'][0]:g}m.tif")
        if net_path.exists():
            check_grid(net_path, transform, cover.shape)
        image = np.ones((*cover.shape, 4))
        bins = np.clip(np.digitize(access, levels) - 1, 0, len(level_colors) - 1)
        for index, color in enumerate(level_colors):
            image[study_mask & (bins == index)] = to_rgba(color)
        image[~study_mask] = (1, 1, 1, 0)
        ax.imshow(image, interpolation="nearest")
        if net_path.exists():
            with rasterio.open(net_path) as source:
                patch_mask = (source.read(1) > 0).astype(float)
            ax.contour(patch_mask, levels=[0.5], colors="#3f007d", linewidths=0.9)
        for (xs, ys), width in major_roads:
            ax.plot(xs, ys, color="#222222", lw=width, alpha=0.7)
        for (name, distance_m), style in zip(groups, ["-", "--", ":"]):
            ax.plot(col + distance_m / cell_m * np.cos(theta), row + distance_m / cell_m * np.sin(theta),
                    color="black", ls=style, lw=1.3)
            ax.text(col, row - distance_m / cell_m - 4, f"{distance_m:g} m", ha="center",
                    va="bottom", fontsize=8, bbox={"fc": "white", "ec": "none", "alpha": 0.7, "pad": 1})
        ax.plot(col, row, marker="*", ms=19, mfc="gold", mec="black")
        ax.set_xlim(0, cover.shape[1])
        ax.set_ylim(cover.shape[0], 0)
        ax.set_axis_off()
        title = "Walk-survey" if scenario == "survey" else scenario.capitalize()
        ax.set_title(f"{title} lawn/garden scenario", fontsize=13)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in level_colors]
    handles += [plt.Line2D([], [], color="#3f007d", lw=1.2),
                plt.Line2D([], [], color="#222222", lw=1.5),
                plt.Line2D([], [], marker="*", ls="", ms=13, mfc="gold", mec="black")]
    labels = level_labels + ["meadow/wetland-grade flower patch (outline)", "major road", site]
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=10)
    fig.suptitle(
        f"Where {small_name} can find {map_resource} in {map_month} — food within ~{small_m:g} m "
        "of each spot, as a multiple of the food-desert line\n"
        "Red areas are hard for small bees to live in or cross; rings show typical ranges of "
        + ", ".join(f"{name} ({distance_m:g} m)" for name, distance_m in groups),
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.93))
    fig.text(0.995, 0.005, "Roads © OpenStreetMap contributors (ODbL) · land cover and paving: "
             "USGS Annual NLCD · tree canopy: USFS", ha="right", va="bottom", fontsize=8,
             color="#555555")
    map_path = report_dir / "food_map.png"
    fig.savefig(map_path, dpi=120)
    plt.close(fig)

    # --- Figure 3: what would help, and which assumption matters most.
    small_name, small_m = groups[0]
    planting = planting_impact(model, study_mask, land, row, col, cell_m, small_m,
                               food[base_s][small_name], bed_place=bed_place)
    focus_months = ["Jul", "Sep"]
    sensitivity = assumption_sensitivity(config, model, base_s, study_mask, row, col, cell_m,
                                         groups, focus_months)
    help_path = report_dir / "what_would_help.png"
    plot_planting_and_sensitivity(help_path, months, line, groups, base_s, food[base_s],
                                  planting, sensitivity, site=site)

    # --- Plain-language markdown.
    lines = [
        f"# Pollinator food report: {config.get('name', 'study area')}",
        "",
        "A provisional estimate of how much flower food bees living at this spot can reach, "
        "and where food is missing nearby. Values come from satellite land cover, measured "
        "paving and tree canopy, and assumed seasonal flower curves; the lawn/garden scenarios "
        "show how much the answer depends on how yards are kept.",
        "",
        "## Key findings",
        "",
    ]
    for name, distance_m in groups:
        states = dict(zip([months[m] for m in season], status[name]))
        enough = [m for m, s in states.items() if s == "enough"]
        depends = [m for m, s in states.items() if s == "depends"]
        desert = [m for m, s in states.items() if s == "desert"]
        lines.append(
            f"- **{name.capitalize()} (~{distance_m:g} m):** enough food in every scenario "
            f"{month_span(enough, months)}; depends on lawns/gardens {month_span(depends, months)}; "
            f"desert in every scenario {month_span(desert, months)}."
        )
    lines.append(f"- **Scenarios compared:** {runs}; the numbers in the calendar are the "
                 f"{base_s} scenario.")
    if season_edge:
        lines.append(
            f"- **Season edges:** {month_span([months[m] for m in season_edge], months)} are below "
            "the line across the whole study area, so that scarcity is the season, not this spot. "
            "Early bloomers (crocus, willow, maple) and late asters/goldenrod are what help here."
        )
    small_env = surroundings[f"{groups[0][1]:g}m"]
    if "impervious_mean" in small_env:
        lines.append(
            f"- **Surroundings (within {groups[0][1]:g} m):** {small_env['impervious_mean']:.0%} paved or "
            f"roofed and {small_env['canopy_mean']:.0%} tree canopy (measured)."
        )
    for scenario in available:
        for name, nets in patches.get(scenario, {}).items():
            first_gap = min(nets)
            largest_gap = max(nets)
            lines.append(
                f"- **Concentrated flower patches ({scenario}, {name}):** nearest is "
                f"{nets[first_gap]['nearest_patch_m']:,.0f} m away; bees willing to cross "
                f"{largest_gap:g} m gaps can reach {nets[largest_gap]['linked_share']:.0%} of all patch area from it."
            )
            break
    lines += [
        "",
        "![Food calendar](food_calendar.png)",
        "",
        "![Food map](food_map.png)",
        "",
        "## What would help",
        "",
        f"Estimated {small_name} food at {site} ({base_s} scenario) if a season-long pollinator bed "
        "(early bulbs through late asters) replaces some lawn:",
        "",
        "| Option | " + " | ".join(months[m] for m in season) + " |",
        "|---|" + "---|" * len(season),
        "| today | " + " | ".join(f"{food[base_s][small_name]['limiting'][m] / line:.2f}×"
                                  for m in season) + " |",
    ] + [
        f"| {label} | " + " | ".join(f"{values[m] / line:.2f}×" for m in season) + " |"
        for label, values in planting.items()
    ] + [
        "",
        "A single bed matters most to the bees nesting right beside it, but it barely moves the "
        "neighbourhood average: averages shift when many yards change together.",
        "",
    ]
    if sensitivity:
        ranked = sorted(
            sensitivity["tests"].items(),
            key=lambda item: -max(abs(item[1]["high"][m] - item[1]["low"][m]) for m in focus_months),
        )
        top_name, top = ranked[0]
        second_name, _ = ranked[1]
        lines += [
            "**Which assumption matters most:** "
            f"{top_name.lower()} moves the {'/'.join(focus_months)} estimate the most "
            f"({', '.join(f'{m}: {top['low'][m]:.1f}–{top['high'][m]:.1f}×' for m in focus_months)}), "
            f"followed by {second_name.lower()}. A neighbourhood walk survey "
            "(see `lawn_survey.example.json`) is the cheapest way to narrow the first.",
            "",
        ]
    lines += [
        "![What would help](what_would_help.png)",
        "",
        "## How to read this",
        "",
        f"- **Food-desert line:** food within a bee's typical range averages below {line:g} "
        "relative units per m² (about a third of a slightly weedy lawn at its spring peak). "
        "Multiples like 2.0× mean twice that.",
        "- **Typical ranges** use an exponential distance decay (Lonsdorf et al. 2009 / InVEST): "
        "nearby flowers count most. Bees can fly farther, at a cost.",
        "- **Scenarios:** *survey* (if present) = your neighbourhood walk tally; "
        "*low* = tidy treated lawns, few gardens; *base* = the author's original guess; "
        "*high* = clover/dandelion-friendly lawns and more beds.",
        "- **Concentrated patches** are connected areas of at least "
        f"{settings['flowering_cell_minimum']:g} per m² holding at least "
        f"{settings['connectivity_patch_minimum_bloom_m2']:g} m² of full-bloom equivalent "
        "(meadows, wetlands, flowering parks).",
        "",
        "## Surroundings",
        "",
        "| Within | Paved/roofed | Tree canopy | Main land cover (satellite class) |",
        "|---|---|---|---|",
    ]
    for key, entry in surroundings.items():
        top = ", ".join(f"{name} {share:.0%}" for name, share in entry["cover"].items() if share >= 0.04)
        imp = f"{entry['impervious_mean']:.0%}" if "impervious_mean" in entry else "–"
        can = f"{entry['canopy_mean']:.0%}" if "canopy_mean" in entry else "–"
        lines.append(f"| {key} | {imp} | {can} | {top} |")
    lines += [
        "",
        f"Study area: {config['radius_miles']:g}-mile radius; this spot is {edge_m:,.0f} m from its edge.",
    ]
    report_path = report_dir / "site_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    info = {
        "site_cell_row_col": [int(row), int(col)],
        "distance_to_study_edge_m": edge_m,
        "desert_line": line,
        "foraging_groups": settings["foraging_groups"],
        "surroundings": surroundings,
        "food_reachable": food,
        "calendar_months": [months[m] for m in season],
        "calendar_status": status,
        "headline_scenario": base_s,
        "planting_ideas": planting,
        "sensitivity": sensitivity,
        "patches": {s: {n: {f"{g:g}": v for g, v in nets.items()} for n, nets in d.items()}
                    for s, d in patches.items()},
    }
    (report_dir / "site_report.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Saved {calendar_path}")
    print(f"Saved {map_path}")
    print(f"Saved {help_path}")
    print(f"Saved {report_path}")


def raster_overlay(path, colors, alpha):
    """Reproject a classified raster to WGS84 and return RGBA pixels and bounds."""
    with rasterio.open(path) as source:
        transform, width, height = calculate_default_transform(
            source.crs, "EPSG:4326", source.width, source.height, *source.bounds
        )
        values = np.zeros((height, width), dtype=source.dtypes[0])
        reproject(
            source=source.read(1), destination=values,
            src_transform=source.transform, src_crs=source.crs,
            dst_transform=transform, dst_crs="EPSG:4326",
            src_nodata=source.nodata, dst_nodata=0,
            resampling=Resampling.nearest,
        )
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    for value, color in colors.items():
        rgb = tuple(int(color.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
        rgba[values == value, :3] = rgb
        rgba[values == value, 3] = alpha
    west = transform.c
    north = transform.f
    east = west + width * transform.a
    south = north + height * transform.e
    return rgba, [[south, west], [north, east]]


def make_interactive_map(config):
    """Build a standalone Leaflet viewer over Indiana's current aerial imagery."""
    cover_path = truth_path(config, "cover.tif")
    conflict_path = truth_path(config, "conflicts.tif")
    for path in [cover_path, conflict_path]:
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run build-truth first")

    center = config["center"]
    viewer = folium.Map(
        location=[center["latitude"], center["longitude"]],
        zoom_start=14, tiles=None, control_scale=True,
    )
    folium.TileLayer(
        tiles=("https://di-ingov.img.arcgis.com/arcgis/rest/services/"
               "CacheWebMercator/IndianaCurrentImageryCacheL19v4/MapServer/"
               "tile/{z}/{y}/{x}"),
        attr=("Indiana Geographic Information Office orthophotography (CC0) | "
              "Overlays © <a href=\"https://www.openstreetmap.org/copyright\">OpenStreetMap</a> "
              "contributors, USGS NLCD, USDA CDL"),
        name="Indiana current aerial imagery", overlay=False,
        max_zoom=23, max_native_zoom=23, show=True,
    ).add_to(viewer)
    folium.TileLayer(
        "OpenStreetMap", name="OpenStreetMap", overlay=False, show=False
    ).add_to(viewer)

    cover_colors = {code: color for code, (_, color) in TRUTH_CLASSES.items()}
    cover_rgba, bounds = raster_overlay(cover_path, cover_colors, 145)
    folium.raster_layers.ImageOverlay(
        image=cover_rgba, bounds=bounds, name="Best-estimate cover",
        opacity=1, interactive=False, cross_origin=False, zindex=3,
    ).add_to(viewer)

    conflict_colors = {
        1: "#fdae61", 2: "#d7191c", 3: "#8e0152", 4: "#2c7bb6",
        5: "#762a83", 6: "#01665e", 7: "#40004b", 8: "#ffff00",
        9: "#ff7f00", 10: "#e31a1c", 11: "#b10026", 12: "#00ffff",
        13: "#984ea3", 14: "#4daf4a", 15: "#000000",
    }
    conflict_rgba, _ = raster_overlay(conflict_path, conflict_colors, 220)
    folium.raster_layers.ImageOverlay(
        image=conflict_rgba, bounds=bounds, name="Source conflicts",
        opacity=1, interactive=False, cross_origin=False, zindex=4, show=False,
    ).add_to(viewer)

    roads_path = osm_path(config, "roads")
    if roads_path.exists():
        roads = gpd.read_file(roads_path).to_crs("EPSG:4326")
        folium.GeoJson(
            json.loads(roads.to_json(default=str)),
            name="OSM road centerlines", show=False,
            style_function=lambda _: {"color": "#ff3b30", "weight": 1.5, "opacity": 0.8},
        ).add_to(viewer)
    natural_path = osm_path(config, "natural")
    if natural_path.exists():
        natural = gpd.read_file(natural_path).to_crs("EPSG:4326")
        folium.GeoJson(
            json.loads(natural.to_json(default=str)),
            name="OSM natural/water features", show=False,
            style_function=lambda _: {
                "color": "#0077be", "weight": 1.5, "fillColor": "#3da5d9", "fillOpacity": 0.25
            },
        ).add_to(viewer)

    area = study_area(config)
    folium.GeoJson(
        area, name="Study boundary",
        style_function=lambda _: {"color": "#ffffff", "weight": 2, "fillOpacity": 0},
    ).add_to(viewer)
    annotations = folium.FeatureGroup(name="Annotations", show=True).add_to(viewer)
    MousePosition(
        position="bottomright", separator=", ", prefix="Coordinates:", num_digits=6
    ).add_to(viewer)
    folium.LayerControl(collapsed=False).add_to(viewer)

    present = []
    with rasterio.open(cover_path) as source:
        values = set(np.unique(source.read(1)))
    for code, (label, color) in TRUTH_CLASSES.items():
        if code in values:
            present.append(
                f'<span style="display:inline-block;width:12px;height:12px;background:{color};'
                f'margin-right:5px"></span>{label}'
            )
    legend = "<br>".join(present)
    viewer.get_root().html.add_child(folium.Element(
        f'<div style="position:fixed;left:10px;bottom:25px;z-index:9999;background:white;'
        f'padding:8px;border:1px solid #777;border-radius:4px;font-size:11px;'
        f'max-height:42vh;overflow:auto"><b>Best-estimate cover</b><br>{legend}</div>'
    ))
    annotation_classes = {
        "lawn": "#66c266", "crop": "#ffd92f", "meadow/old field": "#a6d854",
        "flower-rich roadside": "#e78ac3", "mowed roadside": "#8da0cb",
        "garden": "#e7298a", "forest edge": "#1b9e77", "wet/open habitat": "#66c2a5",
        "uncertain": "#666666",
    }
    options = "".join(f'<option value="{label}">{label}</option>' for label in annotation_classes)
    viewer.get_root().html.add_child(folium.Element(
        '<div id="annotation-panel" style="position:fixed;left:50px;top:10px;z-index:9999;'
        'background:white;padding:8px;border:1px solid #777;border-radius:4px;font-size:12px">'
        '<b>Point annotations</b><br>'
        '<label><input id="annotation-mode" type="checkbox" checked> Label map clicks</label><br>'
        f'<select id="annotation-class" style="width:170px;margin-top:4px">{options}</select><br>'
        '<input id="annotation-note" placeholder="optional note" style="width:164px;margin-top:4px"><br>'
        '<button id="annotation-undo" style="margin-top:4px">Undo</button> '
        '<button id="annotation-export">Export GeoJSON</button> '
        '<button id="annotation-clear">Clear</button>'
        '</div>'
    ))
    map_name = viewer.get_name()
    annotation_layer = annotations.get_name()
    storage_key = f"bees_annotations_{config.get('dataset_id', 'main')}"
    class_json = json.dumps(annotation_classes)
    annotation_js = f"""
    document.addEventListener('DOMContentLoaded', function() {{
    const annotationColors = {class_json};
    const annotationStorageKey = {json.dumps(storage_key)};
    let beeAnnotations = JSON.parse(localStorage.getItem(annotationStorageKey) || '[]');
    function saveBeeAnnotations() {{
      localStorage.setItem(annotationStorageKey, JSON.stringify(beeAnnotations));
    }}
    function drawBeeAnnotations() {{
      {annotation_layer}.clearLayers();
      beeAnnotations.forEach((item, index) => {{
        const marker = L.circleMarker([item.latitude, item.longitude], {{
          radius: 6, color: '#ffffff', weight: 2,
          fillColor: annotationColors[item.label] || '#666666', fillOpacity: 1
        }});
        const note = item.note ? '<br>' + item.note : '';
        marker.bindPopup('<b>' + item.label + '</b>' + note + '<br><small>' +
          item.latitude.toFixed(6) + ', ' + item.longitude.toFixed(6) + '</small>');
        marker.addTo({annotation_layer});
      }});
    }}
    drawBeeAnnotations();
    {map_name}.on('click', function(event) {{
      if (!document.getElementById('annotation-mode').checked) return;
      const label = document.getElementById('annotation-class').value;
      const note = document.getElementById('annotation-note').value.trim();
      beeAnnotations.push({{
        longitude: event.latlng.lng, latitude: event.latlng.lat,
        label: label, note: note, observed_at: new Date().toISOString(),
        method: 'aerial-map annotation'
      }});
      saveBeeAnnotations();
      drawBeeAnnotations();
    }});
    document.getElementById('annotation-undo').onclick = function() {{
      beeAnnotations.pop(); saveBeeAnnotations(); drawBeeAnnotations();
    }};
    document.getElementById('annotation-clear').onclick = function() {{
      if (confirm('Delete all point annotations for this test map?')) {{
        beeAnnotations = []; saveBeeAnnotations(); drawBeeAnnotations();
      }}
    }};
    document.getElementById('annotation-export').onclick = function() {{
      const geojson = {{type: 'FeatureCollection', features: beeAnnotations.map(item => ({{
        type: 'Feature', geometry: {{type: 'Point', coordinates: [item.longitude, item.latitude]}},
        properties: {{label: item.label, note: item.note, observed_at: item.observed_at,
                      method: item.method}}
      }}))}};
      const blob = new Blob([JSON.stringify(geojson, null, 2)], {{type: 'application/geo+json'}});
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = 'bees-{config.get('dataset_id', 'main')}-annotations.geojson';
      link.click();
      URL.revokeObjectURL(link.href);
    }};
    L.DomEvent.disableClickPropagation(document.getElementById('annotation-panel'));
    }});
    """
    viewer.get_root().script.add_child(folium.Element(annotation_js))
    output = area_dir(config) / "interactive_map.html"
    viewer.save(output)
    print(f"Saved {output}")


def fetch_nlcd(config):
    """Download actual Annual NLCD class values through the USGS WCS service."""
    area = study_area(config)
    save_study_area(area, config)
    projected = area.to_crs("EPSG:5070")
    west, south, east, north = projected.total_bounds
    year = config["nlcd_year"]
    service = (
        "https://dmsdata.cr.usgs.gov/geoserver/"
        "mrlc_Land-Cover-Native_conus_year_data/wcs"
    )
    params = {
        "service": "WCS",
        "version": "1.0.0",
        "request": "GetCoverage",
        "coverage": "Land-Cover-Native_conus_year_data",
        "format": "GeoTIFF",
        "crs": "EPSG:5070",
        "bbox": f"{west},{south},{east},{north}",
        "resx": 30,
        "resy": 30,
        "time": f"{year}-01-01T00:00:00.000Z",
    }
    print(f"Requesting USGS Annual NLCD {year} ...", flush=True)
    response = requests.get(service, params=params, timeout=180)
    response.raise_for_status()
    if not response.headers.get("content-type", "").startswith("image/"):
        raise RuntimeError(f"USGS WCS did not return a raster: {response.text[:500]}")
    DATA.mkdir(exist_ok=True)
    raw_path = DATA / f"nlcd_{year}_bbox.tif"
    raw_path.write_bytes(response.content)
    path = DATA / f"nlcd_{year}.tif"
    with rasterio.open(raw_path) as source:
        clipped, transform = mask(source, projected.geometry, crop=True, nodata=250)
        profile = source.profile.copy()
        profile.update(
            height=clipped.shape[1],
            width=clipped.shape[2],
            transform=transform,
            compress="deflate",
        )
        with rasterio.open(path, "w", **profile) as destination:
            destination.write(clipped)
    raw_path.unlink()
    metadata = {
        "source": "USGS Annual NLCD Collection 1.2 Land Cover",
        "year": year,
        "service_request": response.url,
        "resolution_m": 30,
        "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (DATA / f"nlcd_{year}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    flat = clipped[0]
    valid_pixels = flat[flat != 250]
    counts = pd.Series(valid_pixels).value_counts().sort_index()
    pixel_area_ha = abs(profile["transform"].a * profile["transform"].e) / 10000
    summary = pd.DataFrame({"class_code": counts.index, "pixels": counts.values})
    summary["class_name"] = summary["class_code"].map(
        lambda code: NLCD_CLASSES.get(code, (f"Unknown code {code}", ""))[0]
    )
    summary["area_hectares"] = summary["pixels"] * pixel_area_ha
    summary["percent"] = 100 * summary["pixels"] / summary["pixels"].sum()
    summary.to_csv(DATA / f"nlcd_{year}_summary.csv", index=False)
    print(f"Saved {path} ({len(response.content) / 1e6:.1f} MB)")


FRACTION_LAYERS = {
    "impervious": {
        "service": (
            "https://dmsdata.cr.usgs.gov/geoserver/"
            "mrlc_Fractional-Impervious-Surface-Native_conus_year_data/wcs"
        ),
        "coverage": "Fractional-Impervious-Surface-Native_conus_year_data",
        "year_key": "nlcd_year",
        "default_year": 2025,
        "annual_time": True,
        "source": "USGS Annual NLCD Collection 1.2 Fractional Impervious Surface",
    },
    "canopy": {
        "service": "https://www.mrlc.gov/geoserver/mrlc_download/wcs",
        "coverage": "mrlc_download:nlcd_tcc_conus_{year}_v2021-4",
        "year_key": "canopy_year",
        "default_year": 2021,
        "annual_time": False,
        "source": "USFS/NLCD Tree Canopy Cover v2021-4 (latest CONUS release)",
    },
}


def fraction_layer_path(kind, year):
    return DATA / f"{kind}_{year}.tif"


def fetch_fraction_layer(config, kind):
    """Download a 0–100 percent cover layer (impervious or tree canopy) via WCS.

    The raster is clipped to the configured study circle. Run it with the
    largest (regional) config so smaller study areas can reuse the file.
    """
    spec = FRACTION_LAYERS[kind]
    year = config.get(spec["year_key"], spec["default_year"])
    area = study_area(config)
    projected = area.to_crs("EPSG:5070")
    west, south, east, north = projected.total_bounds
    params = {
        "service": "WCS", "version": "1.0.0", "request": "GetCoverage",
        "coverage": spec["coverage"].format(year=year), "format": "GeoTIFF",
        "crs": "EPSG:5070", "bbox": f"{west},{south},{east},{north}",
        "resx": 30, "resy": 30,
    }
    if spec["annual_time"]:
        params["time"] = f"{year}-01-01T00:00:00.000Z"
    print(f"Requesting {spec['source']} {year} ...", flush=True)
    response = requests.get(spec["service"], params=params, timeout=300)
    response.raise_for_status()
    if not response.headers.get("content-type", "").startswith("image/"):
        raise RuntimeError(f"WCS did not return a raster: {response.text[:500]}")
    DATA.mkdir(exist_ok=True)
    raw_path = DATA / f"{kind}_{year}_bbox.tif"
    raw_path.write_bytes(response.content)
    path = fraction_layer_path(kind, year)
    with rasterio.open(raw_path) as source:
        data = source.read(1)
        valid = data <= 100
        percent = np.where(valid, data, 255).astype(np.uint8)
        profile = source.profile.copy()
        profile.update(dtype="uint8", nodata=255, compress="deflate", count=1)
        memory_profile = profile.copy()
        with rasterio.io.MemoryFile() as memory:
            with memory.open(**memory_profile) as dataset:
                dataset.write(percent, 1)
                clipped, transform = mask(dataset, projected.geometry, crop=True, nodata=255)
        profile.update(height=clipped.shape[1], width=clipped.shape[2], transform=transform)
        with rasterio.open(path, "w", **profile) as destination:
            destination.write(clipped)
    raw_path.unlink()
    values = clipped[0][clipped[0] <= 100]
    metadata = {
        "source": spec["source"],
        "year": year,
        "units": "percent of 30 m pixel",
        "service_request": response.url,
        "resolution_m": 30,
        "mean_percent": float(values.mean()) if values.size else None,
        "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (DATA / f"{kind}_{year}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {path} (mean {metadata['mean_percent']:.1f}% over the study circle)")


NLCD_CLASSES = {
    11: ("Open water", "#466b9f"),
    12: ("Snow/ice", "#d1def8"),
    21: ("Developed, open space", "#dec5c5"),
    22: ("Developed, low intensity", "#d99282"),
    23: ("Developed, medium intensity", "#eb0000"),
    24: ("Developed, high intensity", "#ab0000"),
    31: ("Barren land", "#b3ac9f"),
    41: ("Deciduous forest", "#68ab5f"),
    42: ("Evergreen forest", "#1c5f2c"),
    43: ("Mixed forest", "#b5c58f"),
    52: ("Shrub/scrub", "#ccb879"),
    71: ("Grassland/herbaceous", "#dfdfc2"),
    81: ("Pasture/hay", "#dcd939"),
    82: ("Cultivated crops", "#ab6c28"),
    90: ("Woody wetlands", "#b8d9eb"),
    95: ("Emergent herbaceous wetlands", "#6c9fb8"),
}


def make_nlcd_preview(config):
    year = config["nlcd_year"]
    path = DATA / f"nlcd_{year}.tif"
    if not path.exists():
        raise FileNotFoundError(f"Run fetch-nlcd first; missing {path}")
    with rasterio.open(path) as source:
        values = source.read(1)
        bounds = source.bounds
        crs = source.crs
    present = [code for code in NLCD_CLASSES if code in np.unique(values)]
    display = np.full(values.shape, np.nan)
    for index, code in enumerate(present):
        display[values == code] = index
    cmap = ListedColormap([NLCD_CLASSES[code][1] for code in present])
    norm = BoundaryNorm(np.arange(-0.5, len(present) + 0.5), cmap.N)
    fig, ax = plt.subplots(figsize=(12, 12))
    image = ax.imshow(
        display,
        extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
        origin="upper",
        cmap=cmap,
        norm=norm,
    )
    roads_path = osm_path(config, "roads")
    if roads_path.exists():
        roads = gpd.read_file(roads_path).to_crs(crs)
        roads = gpd.clip(roads, study_area(config).to_crs(crs).geometry.iloc[0])
        roads = roads[roads.geometry.geom_type.isin(["LineString", "MultiLineString"])]
        roads.plot(ax=ax, color="#333333", linewidth=0.25, alpha=0.35)
    area = study_area(config).to_crs(crs)
    area.boundary.plot(ax=ax, color="#111111", linewidth=1.0)
    handles = [
        plt.Line2D([0], [0], marker="s", linestyle="", color=NLCD_CLASSES[code][1],
                   label=NLCD_CLASSES[code][0], markersize=8)
        for code in present
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.9)
    ax.set_title(f"Fort Wayne study area — USGS Annual NLCD {year}")
    ax.set_axis_off()
    output = regional_dir() / f"nlcd_{year}_preview.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    print(f"Saved {output}")


def make_preview(config):
    area = study_area(config).to_crs("EPSG:3857")
    styles = {
        "landuse": ("#d9c89e", 0.40, 0.2),
        "natural": ("#72ad72", 0.50, 0.3),
        "managed_green": ("#a8d88d", 0.65, 0.4),
        "roads": ("#4d4d4d", 0.75, 0.7),
    }
    fig, ax = plt.subplots(figsize=(12, 12))
    area.boundary.plot(ax=ax, color="#222222", linewidth=1.2, zorder=10)
    for layer_name, (color, alpha, width) in styles.items():
        path = osm_path(config, layer_name)
        if not path.exists():
            continue
        layer = gpd.read_file(path).to_crs("EPSG:3857")
        layer = gpd.clip(layer, area.geometry.iloc[0])
        if layer.empty:
            continue
        polygons = layer[layer.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
        lines = layer[layer.geometry.geom_type.isin(["LineString", "MultiLineString"])]
        if not polygons.empty:
            polygons.plot(ax=ax, color=color, alpha=alpha, edgecolor=color, linewidth=width)
        if not lines.empty:
            lines.plot(ax=ax, color=color, alpha=alpha, linewidth=width)
    try:
        cx.add_basemap(ax, source=cx.providers.CartoDB.Positron, attribution_size=6)
    except Exception as exc:
        print(f"Basemap unavailable; continuing without it: {exc}")
    ax.set_title(f"{config['name']} — raw OpenStreetMap evidence")
    ax.set_axis_off()
    path = regional_dir() / "osm_preview.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print(f"Saved {path}")


SITE_ANALYSES = [("Jun", "nectar"), ("Jul", "pollen")]


def build_site(config):
    """Clean rebuild of one study area, from local OSM extract to site report.

    Removes the area's previous generated outputs first so the report can never
    pick up a stale scenario or analysis. Regional rasters in data/ are reused.
    """
    for part in ("landscape", "resources", "food_deserts", "connectivity", "report"):
        shutil.rmtree(area_dir(config, part), ignore_errors=True)
    extract_osm_pbf(config)
    build_truth(config)
    make_interactive_map(config)
    # The walk survey describes one neighbourhood, so a site opts in to it explicitly.
    scenarios = ["low", "base", "high"] + (["survey"] if config.get("use_lawn_survey") else [])
    for scenario in scenarios:
        build_resource_preview(config, scenario)
        for month_name, resource in SITE_ANALYSES:
            build_food_deserts(config, month_name, resource, scenario)
            build_food_connectivity(config, month_name, resource, scenario)
    build_site_report(config)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "area", "fetch-osm", "extract-osm-pbf", "fetch-cdl", "fetch-nlcd", "build-truth",
            "preview", "preview-cdl", "preview-nlcd", "preview-truth", "interactive-map",
            "build-resources",
            "build-food-deserts",
            "build-food-connectivity",
            "site-report",
            "build-site",
            "fetch-impervious",
            "fetch-canopy",
        ],
    )
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--radius-miles", type=float, help="Override the configured radius")
    parser.add_argument("--osm-tiles", type=int, help="Override OSM tiles per side")
    parser.add_argument("--osm-layer", choices=list(OSM_QUERIES), help="Fetch one OSM layer")
    parser.add_argument("--force", action="store_true", help="Replace existing downloaded layers")
    parser.add_argument("--month", default="Jun", help="Month for food-desert maps (default: Jun)")
    parser.add_argument(
        "--resource", choices=["nectar", "pollen", "night_nectar"], default="nectar",
        help="Resource channel for food-desert maps (default: nectar)",
    )
    parser.add_argument(
        "--scenario", choices=SCENARIO_CHOICES, default="base",
        help="Lawn/garden scenario from resource_model.json, or 'survey' from "
             "data/lawn_survey.json (default: base)",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    if args.radius_miles is not None:
        config["radius_miles"] = args.radius_miles
    if args.osm_tiles is not None:
        config["osm_tiles_per_side"] = args.osm_tiles
    if args.command == "area":
        save_study_area(study_area(config), config)
    elif args.command == "fetch-osm":
        fetch_osm(config, force=args.force, selected_layer=args.osm_layer)
    elif args.command == "extract-osm-pbf":
        extract_osm_pbf(config)
    elif args.command == "fetch-cdl":
        fetch_cdl(config)
    elif args.command == "fetch-nlcd":
        fetch_nlcd(config)
    elif args.command == "build-truth":
        build_truth(config)
    elif args.command == "preview":
        make_preview(config)
    elif args.command == "preview-cdl":
        make_cdl_preview(config)
    elif args.command == "preview-nlcd":
        make_nlcd_preview(config)
    elif args.command == "preview-truth":
        make_truth_preview(config)
    elif args.command == "interactive-map":
        make_interactive_map(config)
    elif args.command == "build-resources":
        build_resource_preview(config, args.scenario)
    elif args.command == "build-food-deserts":
        build_food_deserts(config, args.month, args.resource, args.scenario)
    elif args.command == "build-food-connectivity":
        build_food_connectivity(config, args.month, args.resource, args.scenario)
    elif args.command == "fetch-impervious":
        fetch_fraction_layer(config, "impervious")
    elif args.command == "fetch-canopy":
        fetch_fraction_layer(config, "canopy")
    elif args.command == "site-report":
        build_site_report(config)
    elif args.command == "build-site":
        build_site(config)


if __name__ == "__main__":
    main()
