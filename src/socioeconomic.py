"""
Socioeconomic data processing and zonal aggregation.
Combines all raster layers into per-zone statistics.
"""
import os
import numpy as np
import geopandas as gpd
import rasterio
from rasterstats import zonal_stats
from shapely.geometry import Point
from shapely.ops import unary_union
from src.config import (
    DATA_PROCESSED, DATA_SOCIO, PUNE_BOUNDS,
    TARGET_CRS, GEO_CRS, WATER_BUFFER_METERS
)


def load_zones():
    """Load ward/zone polygons."""
    ward_path = os.path.join(DATA_SOCIO, "pune_wards.geojson")
    if not os.path.exists(ward_path):
        print("ERROR: No ward boundaries found. Run download.py first.")
        return None

    zones = gpd.read_file(ward_path)

    # Ensure we have an ID column
    if "zone_id" not in zones.columns:
        if "wardnum" in zones.columns:
            zones["zone_id"] = "WARD_" + zones["wardnum"].astype(str).str.zfill(2)
        elif "WARD_NO" in zones.columns:
            zones["zone_id"] = zones["WARD_NO"]
        elif "name" in zones.columns:
            zones["zone_id"] = zones["name"]
        else:
            zones["zone_id"] = [f"ZONE_{i}" for i in range(len(zones))]

    if "zone_name" not in zones.columns:
        if "Name2" in zones.columns:
            zones["zone_name"] = zones["Name2"]
        elif "Name1" in zones.columns:
            zones["zone_name"] = zones["Name1"]
        else:
            zones["zone_name"] = zones["zone_id"]

    print(f"Loaded {len(zones)} zones")
    return zones


def compute_zone_stats(zones, raster_path, stat_name, stats=["mean"]):
    """Compute zonal statistics for a raster layer."""
    if not os.path.exists(raster_path):
        print(f"WARNING: {raster_path} not found. Setting {stat_name} to NaN.")
        for stat in stats:
            zones[f"{stat_name}_{stat}"] = np.nan
        return zones

    results = zonal_stats(
        zones.to_crs(TARGET_CRS),  # reproject to match raster CRS
        raster_path,
        stats=stats,
        nodata=np.nan,
    )

    for stat in stats:
        zones[f"{stat_name}_{stat}"] = [r.get(stat, np.nan) for r in results]
        valid = zones[f"{stat_name}_{stat}"].dropna()
        if len(valid) > 0:
            print(f"  {stat_name}_{stat}: min={valid.min():.3f}, max={valid.max():.3f}, mean={valid.mean():.3f}")

    return zones


def compute_segmentation_ratios(zones, seg_path):
    """Compute percentage of each land cover class per zone."""
    if not os.path.exists(seg_path):
        print("WARNING: No segmentation. Using NDVI-based estimates.")
        zones["vegetation_pct"] = np.nan
        zones["built_pct"] = np.nan
        zones["bare_pct"] = np.nan
        return zones

    # Use count of each class
    class_stats = zonal_stats(
        zones.to_crs(TARGET_CRS),
        seg_path,
        categorical=True,
        nodata=255,
    )

    veg_pct = []
    built_pct = []
    bare_pct = []

    for stat in class_stats:
        total = sum(stat.values()) if stat else 1
        veg = stat.get(1, 0)     # vegetation class
        built = stat.get(2, 0)   # built surface class
        bare = stat.get(3, 0)    # bare ground class

        veg_pct.append(veg / total * 100 if total > 0 else 0)
        built_pct.append(built / total * 100 if total > 0 else 0)
        bare_pct.append(bare / total * 100 if total > 0 else 0)

    zones["vegetation_pct"] = veg_pct
    zones["built_pct"] = built_pct
    zones["bare_pct"] = bare_pct

    print(f"  Avg vegetation: {np.mean(veg_pct):.1f}%")
    print(f"  Avg built-up: {np.mean(built_pct):.1f}%")

    return zones


def compute_water_access(zones):
    """
    Check if each zone has water infrastructure within buffer distance.
    Returns True/False per zone.
    """
    water_path = os.path.join(DATA_SOCIO, "pune_water.geojson")

    if not os.path.exists(water_path):
        print("WARNING: No water data. Assuming all zones have water access.")
        zones["water_access"] = True
        return zones

    water = gpd.read_file(water_path)

    # Project to UTM for accurate distance calculation
    zones_utm = zones.to_crs(TARGET_CRS)
    water_utm = water.to_crs(TARGET_CRS)

    # Create buffer around water features
    water_buffer = unary_union(water_utm.geometry.buffer(WATER_BUFFER_METERS))

    # Check intersection
    zones["water_access"] = zones_utm.geometry.intersects(water_buffer)

    access_count = zones["water_access"].sum()
    print(f"  {access_count}/{len(zones)} zones have water access within {WATER_BUFFER_METERS}m")

    return zones


def aggregate_all():
    """Run full aggregation pipeline."""
    print("=== Aggregating all layers per zone ===\n")

    # 1. Load zones
    zones = load_zones()
    if zones is None:
        return None

    # 2. NDVI stats
    print("\n--- NDVI ---")
    ndvi_path = os.path.join(DATA_PROCESSED, "ndvi.tif")
    zones = compute_zone_stats(zones, ndvi_path, "ndvi", ["mean", "min"])

    # 3. LST stats
    print("\n--- LST ---")
    lst_path = os.path.join(DATA_PROCESSED, "lst.tif")
    zones = compute_zone_stats(zones, lst_path, "lst", ["mean", "max"])

    # 4. Population
    print("\n--- Population ---")
    pop_path = os.path.join(DATA_PROCESSED, "population.tif")
    zones = compute_zone_stats(zones, pop_path, "population", ["sum", "mean"])

    # 5. Nightlight (income proxy)
    print("\n--- Nightlight ---")
    nl_path = os.path.join(DATA_PROCESSED, "nightlight.tif")
    zones = compute_zone_stats(zones, nl_path, "nightlight", ["mean"])

    # 6. Segmentation ratios
    print("\n--- Segmentation ---")
    seg_path = os.path.join(DATA_PROCESSED, "segmentation.tif")
    zones = compute_segmentation_ratios(zones, seg_path)

    # 7. Water access
    print("\n--- Water Access ---")
    zones = compute_water_access(zones)

    # 8. Compute zone area (km2)
    zones_utm = zones.to_crs(TARGET_CRS)
    zones["area_km2"] = zones_utm.geometry.area / 1e6

    # Save
    output_path = os.path.join(DATA_PROCESSED, "zones_with_stats.geojson")
    zones.to_file(output_path, driver="GeoJSON")
    print(f"\nZones with all stats saved: {output_path}")
    print(f"Columns: {list(zones.columns)}")

    return zones


if __name__ == "__main__":
    aggregate_all()
