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
import osm2geojson
import pandas as pd
import requests
from pyproj import Transformer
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
    """Request a clipped USDA Cropland Data Layer GeoTIFF.

    CropScape expects its bounding box in the CONUS Albers CRS (EPSG:5070).
    """
    area = study_area(config)
    save_study_area(area)
    west, south, east, north = area.total_bounds
    transform = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    x1, y1 = transform.transform(west, south)
    x2, y2 = transform.transform(east, north)
    params = {
        "year": config["cdl_year"],
        "bbox": f"{min(x1, x2)},{min(y1, y2)},{max(x1, x2)},{max(y1, y2)}",
    }
    service = "https://nassgeodata.gmu.edu/axis2/services/CDLService/GetCDLFile"
    print(f"Requesting USDA CDL {config['cdl_year']} clip ...", flush=True)
    response = requests.get(service, params=params, timeout=180)
    response.raise_for_status()
    match = re.search(r"<returnURL>\s*(.*?)\s*</returnURL>", response.text)
    if not match:
        raise RuntimeError(f"CropScape did not return a file URL: {response.text[:500]}")
    file_url = match.group(1).replace("http://", "https://")
    raster = requests.get(file_url, timeout=180)
    raster.raise_for_status()
    path = DATA / f"cdl_{config['cdl_year']}.tif"
    path.write_bytes(raster.content)
    metadata = {
        "source": "USDA NASS Cropland Data Layer via CropScape",
        "year": config["cdl_year"],
        "service_request": response.url,
        "download_url": file_url,
        "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (DATA / f"cdl_{config['cdl_year']}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {path} ({len(raster.content) / 1e6:.1f} MB)")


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
    parser.add_argument("command", choices=["area", "fetch-osm", "fetch-cdl", "preview"])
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
    elif args.command == "preview":
        make_preview(config)


if __name__ == "__main__":
    main()
