"""
NDVI (Normalized Difference Vegetation Index) computation.
NDVI = (NIR - RED) / (NIR + RED)

Values:
  -1 to 0: Water, built surfaces, bare ground
  0 to 0.2: Bare soil, sparse vegetation
  0.2 to 0.4: Grass, shrubs
  0.4 to 0.6: Moderate vegetation
  0.6 to 1.0: Dense, healthy vegetation (trees)
"""
import os
import numpy as np
import rasterio
from src.config import DATA_PROCESSED


def compute_ndvi():
    """Compute NDVI from preprocessed NIR and RED bands."""
    nir_path = os.path.join(DATA_PROCESSED, "sentinel2_nir.tif")
    red_path = os.path.join(DATA_PROCESSED, "sentinel2_red.tif")

    with rasterio.open(nir_path) as nir_src:
        nir = nir_src.read(1).astype(np.float32)
        profile = nir_src.profile.copy()

    with rasterio.open(red_path) as red_src:
        red = red_src.read(1).astype(np.float32)

    # Handle division by zero
    denominator = nir + red
    denominator[denominator == 0] = np.nan

    ndvi = (nir - red) / denominator

    # Clip to valid range
    ndvi = np.clip(ndvi, -1.0, 1.0)

    # Save
    profile.update(dtype=rasterio.float32, count=1, nodata=np.nan)
    output_path = os.path.join(DATA_PROCESSED, "ndvi.tif")
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(ndvi, 1)

    # Print stats
    valid = ndvi[~np.isnan(ndvi)]
    print(f"NDVI computed: {output_path}")
    print(f"  Min: {valid.min():.3f}, Max: {valid.max():.3f}, Mean: {valid.mean():.3f}")
    print(f"  Low vegetation (< 0.2): {(valid < 0.2).sum() / len(valid) * 100:.1f}%")
    print(f"  Moderate (0.2-0.4): {((valid >= 0.2) & (valid < 0.4)).sum() / len(valid) * 100:.1f}%")
    print(f"  Dense (>= 0.4): {(valid >= 0.4).sum() / len(valid) * 100:.1f}%")

    return output_path


if __name__ == "__main__":
    compute_ndvi()
