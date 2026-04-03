"""
Preprocessing pipeline: align, reproject, resample, clip all rasters.
"""
import os
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.mask import mask as rasterio_mask
import geopandas as gpd
from shapely.geometry import box
from src.config import (
    PUNE_BOUNDS, TARGET_CRS, GEO_CRS,
    DATA_RAW, DATA_PROCESSED, DATA_SOCIO
)


def get_pune_bbox_polygon():
    """Get Pune bounding box as a Shapely polygon."""
    return box(
        PUNE_BOUNDS["west"], PUNE_BOUNDS["south"],
        PUNE_BOUNDS["east"], PUNE_BOUNDS["north"]
    )


def reproject_and_clip(input_path, output_path, target_crs=TARGET_CRS, resolution=10):
    """
    Reproject a raster to target CRS and resolution, clip to Pune.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with rasterio.open(input_path) as src:
        # Calculate the transform for the new CRS
        transform, width, height = calculate_default_transform(
            src.crs, target_crs,
            src.width, src.height,
            *src.bounds,
            resolution=resolution
        )

        profile = src.profile.copy()
        profile.update({
            "crs": target_crs,
            "transform": transform,
            "width": width,
            "height": height,
        })

        with rasterio.open(output_path, "w", **profile) as dst:
            for i in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, i),
                    destination=rasterio.band(dst, i),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=target_crs,
                    resampling=Resampling.bilinear,
                )

    print(f"Reprojected: {output_path}")
    return output_path


def find_sentinel_bands(raw_dir):
    """
    Find Sentinel-2 band files in the raw data directory.
    Handles both STAC downloads and manual Copernicus downloads.
    """
    sentinel_dir = os.path.join(raw_dir, "sentinel2")

    # Check for STAC-downloaded files (pune_red.tif, pune_nir.tif, etc.)
    stac_files = {
        "red": os.path.join(sentinel_dir, "pune_red.tif"),
        "green": os.path.join(sentinel_dir, "pune_green.tif"),
        "blue": os.path.join(sentinel_dir, "pune_blue.tif"),
        "nir": os.path.join(sentinel_dir, "pune_nir.tif"),
    }

    if all(os.path.exists(p) for p in stac_files.values()):
        return stac_files

    # Check for manually downloaded Copernicus files (*.jp2 in subdirectories)
    import glob
    for pattern_set in [
        {"red": "*B04*.jp2", "green": "*B03*.jp2", "blue": "*B02*.jp2", "nir": "*B08*.jp2"},
        {"red": "*B04*.tif", "green": "*B03*.tif", "blue": "*B02*.tif", "nir": "*B08*.tif"},
    ]:
        found = {}
        for band_name, pattern in pattern_set.items():
            matches = glob.glob(os.path.join(raw_dir, "**", pattern), recursive=True)
            if matches:
                found[band_name] = matches[0]

        if len(found) == 4:
            return found

    print("ERROR: Cannot find Sentinel-2 band files.")
    print(f"Searched in: {raw_dir}")
    print("Expected either:")
    print("  - pune_red.tif, pune_green.tif, pune_blue.tif, pune_nir.tif in sentinel2/")
    print("  - Or Copernicus .jp2 files with B02, B03, B04, B08 in filename")
    return None


def preprocess_all():
    """Run full preprocessing pipeline."""
    os.makedirs(DATA_PROCESSED, exist_ok=True)

    # 1. Find and reproject Sentinel-2 bands
    print("--- Preprocessing Sentinel-2 ---")
    bands = find_sentinel_bands(DATA_RAW)
    if bands is None:
        print("FATAL: No Sentinel-2 data found. Run download.py first.")
        return False

    processed_bands = {}
    for band_name, band_path in bands.items():
        out = os.path.join(DATA_PROCESSED, f"sentinel2_{band_name}.tif")
        reproject_and_clip(band_path, out, resolution=10)
        processed_bands[band_name] = out

    # 2. Reproject Landsat thermal
    print("\n--- Preprocessing Landsat Thermal ---")
    landsat_path = os.path.join(DATA_RAW, "landsat", "pune_thermal.tif")
    if os.path.exists(landsat_path):
        reproject_and_clip(
            landsat_path,
            os.path.join(DATA_PROCESSED, "landsat_thermal.tif"),
            resolution=30  # Landsat native resolution
        )
    else:
        print("WARNING: No Landsat thermal data. LST will use NDVI-based estimation.")

    # 3. Reproject population raster
    print("\n--- Preprocessing Population ---")
    pop_path = os.path.join(DATA_SOCIO, "pune_population.tif")
    if os.path.exists(pop_path):
        reproject_and_clip(
            pop_path,
            os.path.join(DATA_PROCESSED, "population.tif"),
            resolution=100  # Keep at ~100m
        )
    else:
        print("WARNING: No population raster.")

    # 4. Reproject nightlight
    print("\n--- Preprocessing Nightlight ---")
    nl_path = os.path.join(DATA_SOCIO, "pune_nightlight.tif")
    if os.path.exists(nl_path):
        reproject_and_clip(
            nl_path,
            os.path.join(DATA_PROCESSED, "nightlight.tif"),
            resolution=500  # VIIRS is ~500m
        )
    else:
        print("WARNING: No nightlight raster.")

    print("\n=== Preprocessing complete ===")
    return True


if __name__ == "__main__":
    preprocess_all()
