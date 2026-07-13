#!/usr/bin/env python3
"""Acquire raw landscape evidence layers for the Fort Wayne bee-map project."""

import argparse
import json
import re
import time
from pathlib import Path

import contextily as cx
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import osm2geojson
import pandas as pd
import rasterio
import requests
from matplotlib.colors import BoundaryNorm, ListedColormap
from pyproj import Transformer
from rasterio.mask import mask
from shapely.geometry import Point


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

OSM_QUERIES = {
    "roads": 'wr["highway"]({bbox});',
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


def save_study_area(area):
    DATA.mkdir(exist_ok=True)
    area.to_file(DATA / "study_area.geojson", driver="GeoJSON")


def overpass_query(query, attempts=4):
    error = None
    for attempt in range(attempts):
        url = OVERPASS_URLS[attempt % len(OVERPASS_URLS)]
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
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Overpass request failed after {attempts} attempts: {error}")


def fetch_osm(config, force=False):
    area = study_area(config)
    save_study_area(area)
    west, south, east, north = area.total_bounds
    area_shape = area.geometry.iloc[0]
    tiles_per_side = config.get("osm_tiles_per_side", 4)
    lon_edges = [west + (east - west) * i / tiles_per_side for i in range(tiles_per_side + 1)]
    lat_edges = [south + (north - south) * i / tiles_per_side for i in range(tiles_per_side + 1)]

    for name, body in OSM_QUERIES.items():
        destination = DATA / f"osm_{name}.geojson"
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
                query = f"[out:json][timeout:180];({body.format(bbox=bbox)});out geom;"
                raw, endpoint = overpass_query(query)
                endpoints.add(endpoint)
                geojson = osm2geojson.json2geojson(raw)
                piece = gpd.GeoDataFrame.from_features(geojson["features"], crs="EPSG:4326")
                if not piece.empty:
                    pieces.append(piece)
                print(f"  tile {row * tiles_per_side + column + 1}/{tiles_per_side ** 2}", flush=True)
                time.sleep(0.5)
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


def fetch_cdl(config):
    """Download a county CDL raster, then crop it locally to the study area."""
    area = study_area(config)
    save_study_area(area)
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
    OUTPUTS.mkdir(exist_ok=True)
    output = OUTPUTS / f"cdl_{year}_preview.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    print(f"Saved {output}")


def fetch_nlcd(config):
    """Download actual Annual NLCD class values through the USGS WCS service."""
    area = study_area(config)
    save_study_area(area)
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
    roads_path = DATA / "osm_roads.geojson"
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
    OUTPUTS.mkdir(exist_ok=True)
    output = OUTPUTS / f"nlcd_{year}_preview.png"
    fig.savefig(output, dpi=180, bbox_inches="tight")
    print(f"Saved {output}")


def make_preview(config):
    area = study_area(config).to_crs("EPSG:3857")
    styles = {
        "osm_landuse.geojson": ("#d9c89e", 0.40, 0.2),
        "osm_natural.geojson": ("#72ad72", 0.50, 0.3),
        "osm_managed_green.geojson": ("#a8d88d", 0.65, 0.4),
        "osm_roads.geojson": ("#4d4d4d", 0.75, 0.7),
    }
    fig, ax = plt.subplots(figsize=(12, 12))
    area.boundary.plot(ax=ax, color="#222222", linewidth=1.2, zorder=10)
    for filename, (color, alpha, width) in styles.items():
        path = DATA / filename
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
    OUTPUTS.mkdir(exist_ok=True)
    path = OUTPUTS / "osm_preview.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=[
            "area", "fetch-osm", "fetch-cdl", "fetch-nlcd",
            "preview", "preview-cdl", "preview-nlcd",
        ],
    )
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--radius-miles", type=float, help="Override the configured radius")
    parser.add_argument("--osm-tiles", type=int, help="Override OSM tiles per side")
    parser.add_argument("--force", action="store_true", help="Replace existing downloaded layers")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.radius_miles is not None:
        config["radius_miles"] = args.radius_miles
    if args.osm_tiles is not None:
        config["osm_tiles_per_side"] = args.osm_tiles
    if args.command == "area":
        save_study_area(study_area(config))
    elif args.command == "fetch-osm":
        fetch_osm(config, force=args.force)
    elif args.command == "fetch-cdl":
        fetch_cdl(config)
    elif args.command == "fetch-nlcd":
        fetch_nlcd(config)
    elif args.command == "preview":
        make_preview(config)
    elif args.command == "preview-cdl":
        make_cdl_preview(config)
    elif args.command == "preview-nlcd":
        make_nlcd_preview(config)


if __name__ == "__main__":
    main()
