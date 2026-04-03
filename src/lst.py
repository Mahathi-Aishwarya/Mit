"""
Land Surface Temperature (LST) computation.
Uses Landsat Band 10 (Thermal Infrared).
Fallback: NDVI-based estimation if no thermal data.
"""
import os
import numpy as np
import rasterio
from src.config import DATA_PROCESSED


def compute_lst_from_landsat():
    """
    Compute LST from Landsat thermal band.
    Uses the single-channel algorithm (simplified).
    """
    thermal_path = os.path.join(DATA_PROCESSED, "landsat_thermal.tif")

    if not os.path.exists(thermal_path):
        print("No Landsat thermal data. Using NDVI-based estimation.")
        return estimate_lst_from_ndvi()

    with rasterio.open(thermal_path) as src:
        thermal = src.read(1).astype(np.float32)
        profile = src.profile.copy()

    # Landsat Collection 2 Level-2 stores surface temp as:
    # LST (Kelvin) = DN * 0.00341802 + 149.0
    # Then convert to Celsius
    lst_kelvin = thermal * 0.00341802 + 149.0
    lst_celsius = lst_kelvin - 273.15

    # Filter unrealistic values
    lst_celsius[(lst_celsius < 0) | (lst_celsius > 60)] = np.nan

    # Save
    profile.update(dtype=rasterio.float32, count=1, nodata=np.nan)
    output_path = os.path.join(DATA_PROCESSED, "lst.tif")
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(lst_celsius, 1)

    valid = lst_celsius[~np.isnan(lst_celsius)]
    print(f"LST computed: {output_path}")
    print(f"  Min: {valid.min():.1f}C, Max: {valid.max():.1f}C, Mean: {valid.mean():.1f}C")

    return output_path


def estimate_lst_from_ndvi():
    """
    Estimate relative LST from NDVI.
    Inverse relationship: low NDVI (concrete) = high temperature.
    This is a valid proxy used in published research.
    """
    ndvi_path = os.path.join(DATA_PROCESSED, "ndvi.tif")

    with rasterio.open(ndvi_path) as src:
        ndvi = src.read(1).astype(np.float32)
        profile = src.profile.copy()

    # Simplified TVX (Temperature-Vegetation Index) approach
    # Assume: LST ranges from 25C (dense forest) to 45C (bare concrete)
    # Linear interpolation based on NDVI
    lst_min = 25.0  # Dense vegetation temperature
    lst_max = 45.0  # Bare surface temperature

    # Normalize NDVI to 0-1 range (clipping negatives)
    ndvi_norm = np.clip(ndvi, 0, 1)

    # Inverse: high NDVI -> low temp, low NDVI -> high temp
    lst_estimated = lst_max - (ndvi_norm * (lst_max - lst_min))
    lst_estimated[np.isnan(ndvi)] = np.nan

    # Save
    profile.update(dtype=rasterio.float32, count=1, nodata=np.nan)
    output_path = os.path.join(DATA_PROCESSED, "lst.tif")
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(lst_estimated, 1)

    valid = lst_estimated[~np.isnan(lst_estimated)]
    print(f"LST estimated from NDVI: {output_path}")
    print(f"  Min: {valid.min():.1f}C, Max: {valid.max():.1f}C, Mean: {valid.mean():.1f}C")
    print("  NOTE: This is an estimation. Real Landsat thermal data would be more accurate.")

    return output_path


def compute_lst():
    """Main entry point: try Landsat first, fall back to NDVI estimation."""
    return compute_lst_from_landsat()


if __name__ == "__main__":
    compute_lst()
