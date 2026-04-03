# TreeSight PRD — AI-Powered Urban Tree Equity Auditor for Pune

## For: Antigravity AI Agent (Claude/Cursor/etc.)

---

## IMPORTANT INSTRUCTIONS FOR THE AI AGENT

1. **DO NOT create implementation plan markdown files.** Just read this PRD and start building.
2. Work through tickets IN ORDER. Each ticket is a self-contained unit.
3. If you need something you cannot get (API key, dataset download, user decision), STOP and tell the human operator exactly what you need, with step-by-step instructions for them to get it.
4. After completing each ticket, say "TICKET [ID] COMPLETE" and move to the next.
5. All code goes in the `D:\MIT\treesight\` project directory.
6. Use Python 3.10+. Use pip for packages.
7. Test each component as you build it. If something fails, debug it before moving on.

---

## PROJECT OVERVIEW

**TreeSight** is an AI-powered geospatial decision system that identifies and prioritizes the best locations in Pune, India to plant trees for maximum environmental and social impact.

**Target City:** Pune, Maharashtra, India
**Bounding Box:** North 18.63, South 18.43, East 73.95, West 73.75

**System Flow:**
```
Satellite Data -> Preprocessing -> AI Segmentation + NDVI/LST
-> Socioeconomic Fusion -> Impact Scoring -> Constraint Filtering
-> Budget Optimization (Knapsack) -> Interactive Dashboard
```

---

## TECH STACK

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| Satellite Processing | rasterio, numpy |
| Segmentation Model | DeepLabV3+ (torchvision pretrained) / segmentation_models_pytorch |
| Geospatial | geopandas, shapely, folium, pydeck |
| Socioeconomic Data | WorldPop, VIIRS Nightlight, OpenStreetMap |
| Optimization | scipy / PuLP |
| Dashboard | Streamlit + streamlit-folium + plotly |
| LLM (optional) | Groq API (free tier, Llama 3) or Google Gemini free |

---

# PHASE 1: PROJECT SETUP & DATA ACQUISITION

---

## TICKET P1-01: Project Scaffolding

**Priority:** CRITICAL
**Estimate:** 10 minutes
**Depends on:** Nothing

### What to do:
Create the project directory structure and install all dependencies.

### Exact steps:

1. Create this folder structure:
```
D:\MIT\treesight\
├── data\
│   ├── raw\              # Downloaded satellite images, shapefiles
│   ├── processed\        # Cleaned, aligned rasters
│   └── socioeconomic\    # Population, nightlight, OSM data
├── models\               # Saved model weights
├── src\
│   ├── __init__.py
│   ├── config.py         # All constants, paths, bounding box
│   ├── download.py       # Data download scripts
│   ├── preprocess.py     # Cloud removal, alignment, clipping
│   ├── ndvi.py           # NDVI computation
│   ├── lst.py            # Land Surface Temperature computation
│   ├── segmentation.py   # DeepLabV3+ inference
│   ├── socioeconomic.py  # Population, income proxy, water
│   ├── scoring.py        # Tree Planting Impact Score
│   ├── optimizer.py      # Knapsack budget optimization
│   └── utils.py          # Shared utilities
├── dashboard\
│   └── app.py            # Streamlit dashboard
├── notebooks\            # Jupyter notebooks for exploration
├── requirements.txt
└── README.md
```

2. Create `requirements.txt` with these exact packages:
```
numpy>=1.24.0
pandas>=2.0.0
geopandas>=0.13.0
rasterio>=1.3.0
shapely>=2.0.0
folium>=0.14.0
streamlit>=1.28.0
streamlit-folium>=0.15.0
plotly>=5.18.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
scipy>=1.11.0
Pillow>=10.0.0
requests>=2.31.0
torch>=2.0.0
torchvision>=0.15.0
segmentation-models-pytorch>=0.3.3
opencv-python>=4.8.0
pyproj>=3.6.0
rasterstats>=0.19.0
osmnx>=1.7.0
PuLP>=2.7.0
```

3. Create `src/config.py`:
```python
import os

# Project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Pune bounding box
PUNE_BOUNDS = {
    "north": 18.63,
    "south": 18.43,
    "east": 73.95,
    "west": 73.75,
}

PUNE_CENTER = [18.53, 73.85]

# CRS
TARGET_CRS = "EPSG:32643"  # UTM Zone 43N (covers Pune)
GEO_CRS = "EPSG:4326"      # Standard lat/lon

# Paths
DATA_RAW = os.path.join(PROJECT_ROOT, "data", "raw")
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")
DATA_SOCIO = os.path.join(PROJECT_ROOT, "data", "socioeconomic")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# Scoring weights
WEIGHTS = {
    "ndvi_deficit": 0.25,
    "lst_excess": 0.25,
    "vulnerability": 0.20,
    "population_density": 0.15,
    "built_up_ratio": 0.15,
}

# Default budget
DEFAULT_TREE_BUDGET = 500
WATER_BUFFER_METERS = 500  # Max distance from water source
```

4. Run: `pip install -r requirements.txt`

### Done when:
- All folders exist
- `pip install` completes without errors
- `python -c "import torch; import rasterio; import geopandas; print('OK')"` prints OK

---

## TICKET P1-02: Download Sentinel-2 Imagery for Pune

**Priority:** CRITICAL
**Estimate:** 30 minutes
**Depends on:** P1-01

### What to do:
Download a cloud-free Sentinel-2 satellite image of Pune. We need bands B2 (Blue), B3 (Green), B4 (Red), B8 (NIR) for NDVI and RGB visualization.

### Option A: Use Google Earth Engine (if you have access)

Create `src/download.py`:

```python
"""
Data download utilities for TreeSight.
Downloads Sentinel-2, Landsat, and auxiliary data for Pune.
"""
import os
import requests
import numpy as np
from src.config import PUNE_BOUNDS, DATA_RAW, DATA_SOCIO

def download_file(url, dest_path):
    """Download a file from URL to destination path."""
    if os.path.exists(dest_path):
        print(f"Already exists: {dest_path}")
        return dest_path

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    print(f"Downloading: {url}")
    print(f"  -> {dest_path}")

    response = requests.get(url, stream=True, timeout=120)
    response.raise_for_status()

    total = int(response.headers.get('content-length', 0))
    downloaded = 0

    with open(dest_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = (downloaded / total) * 100
                print(f"\r  Progress: {pct:.1f}%", end="", flush=True)

    print(f"\n  Done: {os.path.getsize(dest_path) / 1e6:.1f} MB")
    return dest_path
```

### Option B: Manual Download (MOST RELIABLE for hackathon)

**IF THE AI AGENT CANNOT DOWNLOAD SENTINEL-2 PROGRAMMATICALLY, TELL THE HUMAN OPERATOR:**

> I need you to download Sentinel-2 data for Pune. Here's exactly how:
>
> 1. Go to https://browser.dataspace.copernicus.eu/
> 2. Create a free account if you don't have one
> 3. In the search box, zoom to Pune, India (18.53N, 73.85E)
> 4. Set filters:
>    - Data source: Sentinel-2
>    - Product type: S2MSI2A (Level-2A, already atmospherically corrected)
>    - Date: Last 3 months
>    - Cloud cover: 0-10%
> 5. Download the first result
> 6. Unzip it into `D:\MIT\treesight\data\raw\sentinel2\`
> 7. The folder will contain `GRANULE\...\IMG_DATA\R10m\` with files like:
>    - `T43QBF_20XX..._B02_10m.jp2` (Blue)
>    - `T43QBF_20XX..._B03_10m.jp2` (Green)
>    - `T43QBF_20XX..._B04_10m.jp2` (Red)
>    - `T43QBF_20XX..._B08_10m.jp2` (NIR)
> 8. Tell me the exact path to these files and I'll continue.

### Option C: Use Planetary Computer STAC API (Programmatic, Free, No Login)

```python
def download_sentinel2_stac():
    """
    Download Sentinel-2 data for Pune via Microsoft Planetary Computer STAC API.
    No authentication required.
    """
    try:
        import pystac_client
        import planetary_computer
    except ImportError:
        print("Installing pystac-client and planetary-computer...")
        os.system("pip install pystac-client planetary-computer")
        import pystac_client
        import planetary_computer

    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    bbox = [PUNE_BOUNDS["west"], PUNE_BOUNDS["south"],
            PUNE_BOUNDS["east"], PUNE_BOUNDS["north"]]

    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime="2025-01-01/2025-12-31",
        query={"eo:cloud_cover": {"lt": 10}},
        max_items=1,
    )

    items = list(search.items())
    if not items:
        print("ERROR: No Sentinel-2 images found. Try expanding date range.")
        return None

    item = items[0]
    print(f"Found: {item.id}, Cloud cover: {item.properties.get('eo:cloud_cover', 'N/A')}%")

    bands = {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir"}
    paths = {}

    for band_key, band_name in bands.items():
        asset = item.assets.get(band_key)
        if asset is None:
            print(f"WARNING: Band {band_key} not found in assets")
            continue

        dest = os.path.join(DATA_RAW, "sentinel2", f"pune_{band_name}.tif")
        os.makedirs(os.path.dirname(dest), exist_ok=True)

        href = planetary_computer.sign(asset.href)
        download_file(href, dest)
        paths[band_name] = dest

    print(f"\nDownloaded {len(paths)} bands to {os.path.join(DATA_RAW, 'sentinel2')}")
    return paths


if __name__ == "__main__":
    print("=== Downloading Sentinel-2 for Pune ===")
    paths = download_sentinel2_stac()
    if paths:
        print("\nBand files:")
        for name, path in paths.items():
            print(f"  {name}: {path}")
    else:
        print("\nFailed. See Option B in PRD for manual download instructions.")
```

**Add to requirements.txt:**
```
pystac-client>=0.7.0
planetary-computer>=1.0.0
```

### Done when:
- You have 4 GeoTIFF/JP2 files for Pune: Blue (B02), Green (B03), Red (B04), NIR (B08)
- Files are in `data/raw/sentinel2/`
- You can open them with rasterio: `rasterio.open(path).read(1).shape` returns a valid shape

---

## TICKET P1-03: Download Landsat Thermal Data for Pune

**Priority:** CRITICAL
**Estimate:** 20 minutes
**Depends on:** P1-01

### What to do:
Download Landsat 8/9 thermal band (Band 10) for LST computation. Same STAC approach.

### Create or add to `src/download.py`:

```python
def download_landsat_stac():
    """
    Download Landsat 8/9 thermal data for Pune via Planetary Computer.
    Band 10 = Thermal Infrared (TIRS) for LST computation.
    """
    try:
        import pystac_client
        import planetary_computer
    except ImportError:
        os.system("pip install pystac-client planetary-computer")
        import pystac_client
        import planetary_computer

    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    bbox = [PUNE_BOUNDS["west"], PUNE_BOUNDS["south"],
            PUNE_BOUNDS["east"], PUNE_BOUNDS["north"]]

    search = catalog.search(
        collections=["landsat-c2-l2"],
        bbox=bbox,
        datetime="2025-01-01/2025-12-31",
        query={"eo:cloud_cover": {"lt": 15}},
        max_items=1,
    )

    items = list(search.items())
    if not items:
        print("ERROR: No Landsat images found.")
        return None

    item = items[0]
    print(f"Found: {item.id}")

    # Landsat thermal band
    thermal_asset = item.assets.get("lwir11") or item.assets.get("ST_B10")
    if thermal_asset is None:
        # Try alternative naming
        print("Available assets:", list(item.assets.keys()))
        print("ERROR: Cannot find thermal band. Tell human operator.")
        return None

    dest = os.path.join(DATA_RAW, "landsat", "pune_thermal.tif")
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    href = planetary_computer.sign(thermal_asset.href)
    download_file(href, dest)

    print(f"Thermal band saved to: {dest}")
    return dest
```

### Done when:
- You have a thermal band GeoTIFF in `data/raw/landsat/pune_thermal.tif`
- `rasterio.open(path).read(1).shape` returns valid shape

---

## TICKET P1-04: Download Pune Ward Boundaries

**Priority:** CRITICAL
**Estimate:** 15 minutes
**Depends on:** P1-01

### What to do:
Download ward/zone boundary polygons for Pune. These define the neighborhoods we score.

### Add to `src/download.py`:

```python
def download_pune_wards():
    """
    Download Pune ward boundaries.
    Try multiple sources in order of reliability.
    """
    dest = os.path.join(DATA_SOCIO, "pune_wards.geojson")
    if os.path.exists(dest):
        print(f"Already exists: {dest}")
        return dest

    os.makedirs(DATA_SOCIO, exist_ok=True)

    # Source 1: DataMeet India administrative boundaries
    sources = [
        # Pune Municipal Corporation wards from community datasets
        "https://raw.githubusercontent.com/datameet/Municipal_Spatial_Data/master/Pune/PMC_Wards.geojson",
        # Alternative: India district boundaries (fallback - larger zones)
        "https://raw.githubusercontent.com/datameet/maps/master/Districts/districts.geojson",
    ]

    for url in sources:
        try:
            print(f"Trying: {url}")
            response = requests.get(url, timeout=30)
            if response.status_code == 200:
                with open(dest, 'w') as f:
                    f.write(response.text)
                print(f"Saved to: {dest}")
                return dest
        except Exception as e:
            print(f"Failed: {e}")
            continue

    # If all sources fail, create a grid-based approximation
    print("WARNING: Could not download ward boundaries. Creating grid approximation.")
    return create_pune_grid(dest)


def create_pune_grid(dest_path):
    """
    Create a grid of rectangular zones over Pune as fallback.
    Each cell is approximately 1km x 1km.
    """
    import geopandas as gpd
    from shapely.geometry import box

    n, s = PUNE_BOUNDS["north"], PUNE_BOUNDS["south"]
    e, w = PUNE_BOUNDS["east"], PUNE_BOUNDS["west"]

    # ~1km grid cells (0.01 degrees ~ 1.1km at this latitude)
    step = 0.01
    zones = []
    zone_id = 0

    lat = s
    while lat < n:
        lon = w
        while lon < e:
            zones.append({
                "geometry": box(lon, lat, lon + step, lat + step),
                "zone_id": f"ZONE_{zone_id:04d}",
                "zone_name": f"Grid Cell {zone_id}",
            })
            zone_id += 1
            lon += step
        lat += step

    gdf = gpd.GeoDataFrame(zones, crs="EPSG:4326")
    gdf.to_file(dest_path, driver="GeoJSON")
    print(f"Created {len(zones)} grid zones at: {dest_path}")
    return dest_path
```

### Done when:
- `data/socioeconomic/pune_wards.geojson` exists
- `geopandas.read_file(path)` loads it with polygon geometries
- The polygons cover Pune's area

---

## TICKET P1-05: Download Socioeconomic Data (WorldPop + VIIRS)

**Priority:** HIGH
**Estimate:** 20 minutes
**Depends on:** P1-01

### What to do:
Download population density (WorldPop) and nightlight intensity (VIIRS) as socioeconomic proxies.

### Add to `src/download.py`:

```python
def download_worldpop():
    """
    Download WorldPop population density raster for Maharashtra/Pune.
    ~100m resolution population count.
    """
    dest = os.path.join(DATA_SOCIO, "pune_population.tif")
    if os.path.exists(dest):
        return dest

    os.makedirs(DATA_SOCIO, exist_ok=True)

    # WorldPop India 2020 population density (constrained)
    # This is a large file (~500MB for all India). We'll crop after download.
    # For hackathon: use the 1km resolution version which is much smaller
    url = "https://data.worldpop.org/GIS/Population_Density/Global_2000_2020_1km/2020/IND/ind_pd_2020_1km.tif"

    temp_path = os.path.join(DATA_SOCIO, "india_population_1km.tif")

    try:
        download_file(url, temp_path)
        # Crop to Pune bounds
        crop_raster_to_pune(temp_path, dest)
        return dest
    except Exception as e:
        print(f"WorldPop download failed: {e}")
        print("\n=== HUMAN OPERATOR NEEDED ===")
        print("Please download manually:")
        print("1. Go to https://hub.worldpop.org/geodata/summary?id=24777")
        print("2. Download the India population density GeoTIFF")
        print(f"3. Save to: {temp_path}")
        print("4. Tell the AI agent to continue")
        return None


def download_viirs_nightlight():
    """
    Download VIIRS nightlight data as economic activity proxy.
    """
    dest = os.path.join(DATA_SOCIO, "pune_nightlight.tif")
    if os.path.exists(dest):
        return dest

    os.makedirs(DATA_SOCIO, exist_ok=True)

    # Use Earth Observation Group monthly composites
    # For hackathon: try NASA GIBS / Planetary Computer
    try:
        import pystac_client
        import planetary_computer

        catalog = pystac_client.Client.open(
            "https://planetarycomputer.microsoft.com/api/stac/v1",
            modifier=planetary_computer.sign_inplace,
        )

        bbox = [PUNE_BOUNDS["west"], PUNE_BOUNDS["south"],
                PUNE_BOUNDS["east"], PUNE_BOUNDS["north"]]

        # Search for VIIRS nightlight data
        search = catalog.search(
            collections=["viirs-nighttime-lights"],
            bbox=bbox,
            max_items=1,
        )

        items = list(search.items())
        if items:
            item = items[0]
            asset = item.assets.get("dnb") or list(item.assets.values())[0]
            href = planetary_computer.sign(asset.href)
            download_file(href, dest)
            return dest

    except Exception as e:
        print(f"VIIRS from Planetary Computer failed: {e}")

    print("\n=== HUMAN OPERATOR NEEDED ===")
    print("Please download VIIRS nightlight data:")
    print("1. Go to https://eogdata.mines.edu/nighttime_light/monthly_notile/v10/")
    print("2. Download latest monthly composite for the area around India")
    print("3. Alternatively: go to Google Earth Engine and export VIIRS for Pune bbox")
    print(f"4. Save the GeoTIFF to: {dest}")
    return None


def crop_raster_to_pune(input_path, output_path):
    """Crop any raster to Pune bounding box."""
    import rasterio
    from rasterio.windows import from_bounds

    with rasterio.open(input_path) as src:
        window = from_bounds(
            PUNE_BOUNDS["west"], PUNE_BOUNDS["south"],
            PUNE_BOUNDS["east"], PUNE_BOUNDS["north"],
            src.transform
        )

        data = src.read(window=window)
        transform = src.window_transform(window)

        profile = src.profile.copy()
        profile.update({
            "height": data.shape[1],
            "width": data.shape[2],
            "transform": transform,
        })

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(data)

    print(f"Cropped to Pune: {output_path}")
```

### Done when:
- Population raster exists (even if low resolution)
- Nightlight raster exists OR you have a plan for synthetic fallback
- Both are cropped to Pune bounds

---

## TICKET P1-06: Download Water Infrastructure from OpenStreetMap

**Priority:** HIGH
**Estimate:** 15 minutes
**Depends on:** P1-01

### What to do:
Download water bodies and water infrastructure for the water availability constraint.

### Add to `src/download.py`:

```python
def download_osm_water():
    """
    Download water features from OpenStreetMap for Pune.
    Includes rivers, lakes, canals, and water pipelines.
    """
    import osmnx as ox

    dest = os.path.join(DATA_SOCIO, "pune_water.geojson")
    if os.path.exists(dest):
        return dest

    os.makedirs(DATA_SOCIO, exist_ok=True)

    n, s = PUNE_BOUNDS["north"], PUNE_BOUNDS["south"]
    e, w = PUNE_BOUNDS["east"], PUNE_BOUNDS["west"]

    try:
        # Download water features
        tags = {"natural": ["water", "wetland"], "waterway": True, "water": True}
        water = ox.features_from_bbox(bbox=(n, s, e, w), tags=tags)

        if water.empty:
            print("WARNING: No water features found. Trying broader tags...")
            tags = {"waterway": True}
            water = ox.features_from_bbox(bbox=(n, s, e, w), tags=tags)

        # Save
        water.to_file(dest, driver="GeoJSON")
        print(f"Saved {len(water)} water features to: {dest}")
        return dest

    except Exception as e:
        print(f"OSM download failed: {e}")
        print("\n=== HUMAN OPERATOR NEEDED ===")
        print("Please download water features:")
        print("1. Go to https://overpass-turbo.eu/")
        print("2. Paste this query:")
        print("""
[out:json][timeout:60];
(
  way["natural"="water"](18.43,73.75,18.63,73.95);
  way["waterway"](18.43,73.75,18.63,73.95);
  relation["natural"="water"](18.43,73.75,18.63,73.95);
);
out body;
>;
out skel qt;
        """)
        print("3. Click Run, then Export -> GeoJSON")
        print(f"4. Save to: {dest}")
        return None


def download_all():
    """Download all required data."""
    print("=" * 60)
    print("TREESIGHT DATA DOWNLOAD")
    print("=" * 60)

    results = {}

    print("\n--- Sentinel-2 ---")
    results["sentinel2"] = download_sentinel2_stac()

    print("\n--- Landsat Thermal ---")
    results["landsat"] = download_landsat_stac()

    print("\n--- Pune Wards ---")
    results["wards"] = download_pune_wards()

    print("\n--- WorldPop Population ---")
    results["population"] = download_worldpop()

    print("\n--- VIIRS Nightlight ---")
    results["nightlight"] = download_viirs_nightlight()

    print("\n--- OSM Water ---")
    results["water"] = download_osm_water()

    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)
    for name, path in results.items():
        status = "OK" if path else "MISSING - needs manual download"
        print(f"  {name}: {status}")

    missing = [k for k, v in results.items() if v is None]
    if missing:
        print(f"\nWARNING: {len(missing)} datasets need manual download.")
        print("See instructions above for each missing dataset.")
    else:
        print("\nAll data downloaded successfully!")

    return results


if __name__ == "__main__":
    download_all()
```

### Done when:
- Water GeoJSON exists in `data/socioeconomic/pune_water.geojson`
- Has polygon or linestring geometries for rivers/canals

---

# PHASE 2: PREPROCESSING & FEATURE EXTRACTION

---

## TICKET P2-01: Preprocess and Align All Rasters

**Priority:** CRITICAL
**Estimate:** 30 minutes
**Depends on:** P1-02, P1-03

### What to do:
Load all satellite bands, reproject to UTM Zone 43N (EPSG:32643), resample to common 10m resolution, and clip to Pune bounds.

### Create `src/preprocess.py`:

```python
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
```

### Done when:
- Reprojected TIFs exist in `data/processed/`
- All are in EPSG:32643 (UTM Zone 43N)
- Running `rasterio.open("data/processed/sentinel2_red.tif").crs` returns `EPSG:32643`

---

## TICKET P2-02: Compute NDVI

**Priority:** CRITICAL
**Estimate:** 15 minutes
**Depends on:** P2-01

### What to do:
Compute NDVI = (NIR - RED) / (NIR + RED) from the preprocessed Sentinel-2 bands.

### Create `src/ndvi.py`:

```python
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
```

### Done when:
- `data/processed/ndvi.tif` exists
- Values range from -1 to 1
- Stats printed show reasonable distribution

---

## TICKET P2-03: Compute Land Surface Temperature (LST)

**Priority:** HIGH
**Estimate:** 20 minutes
**Depends on:** P2-01

### What to do:
Compute LST from Landsat thermal band. If Landsat data is unavailable, estimate from NDVI (higher NDVI = lower temperature).

### Create `src/lst.py`:

```python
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
```

### Done when:
- `data/processed/lst.tif` exists
- Values are in Celsius (roughly 20-50C range for Pune)
- Stats printed

---

# PHASE 3: AI SEGMENTATION

---

## TICKET P3-01: Land Cover Segmentation with DeepLabV3+

**Priority:** CRITICAL
**Estimate:** 45 minutes
**Depends on:** P2-01

### What to do:
Run DeepLabV3+ pretrained model on the Sentinel-2 RGB image to classify each pixel as: vegetation, built-up, bare ground, or water.

### Create `src/segmentation.py`:

```python
"""
Land cover segmentation using DeepLabV3+.
Classifies each pixel into: vegetation, built surface, bare ground, water.
"""
import os
import numpy as np
import rasterio
from rasterio.windows import Window
import torch
import torchvision.transforms as T
from PIL import Image
from src.config import DATA_PROCESSED, MODELS_DIR


# Class mapping for our use case
CLASSES = {
    0: "background",
    1: "vegetation",    # Trees, grass, shrubs
    2: "built_surface", # Buildings, roads, concrete
    3: "bare_ground",   # Exposed soil
    4: "water",         # Rivers, lakes
}


def load_deeplabv3():
    """Load pretrained DeepLabV3+ model."""
    print("Loading DeepLabV3+ (pretrained on COCO)...")

    model = torch.hub.load(
        'pytorch/vision:v0.15.0',
        'deeplabv3_resnet101',
        pretrained=True
    )
    model.eval()

    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Model loaded on: {device}")

    return model, device


def create_rgb_image(processed_dir):
    """
    Create an RGB image from preprocessed Sentinel-2 bands.
    Returns numpy array (H, W, 3) normalized to 0-255.
    """
    red_path = os.path.join(processed_dir, "sentinel2_red.tif")
    green_path = os.path.join(processed_dir, "sentinel2_green.tif")
    blue_path = os.path.join(processed_dir, "sentinel2_blue.tif")

    with rasterio.open(red_path) as src:
        red = src.read(1).astype(np.float32)
        profile = src.profile.copy()

    with rasterio.open(green_path) as src:
        green = src.read(1).astype(np.float32)

    with rasterio.open(blue_path) as src:
        blue = src.read(1).astype(np.float32)

    # Stack to RGB
    rgb = np.stack([red, green, blue], axis=-1)

    # Normalize to 0-255 (Sentinel-2 L2A values are typically 0-10000)
    for i in range(3):
        band = rgb[:, :, i]
        valid = band[band > 0]
        if len(valid) > 0:
            p2, p98 = np.percentile(valid, [2, 98])
            rgb[:, :, i] = np.clip((band - p2) / (p98 - p2) * 255, 0, 255)

    rgb = rgb.astype(np.uint8)

    # Save RGB composite
    rgb_path = os.path.join(processed_dir, "rgb_composite.tif")
    rgb_profile = profile.copy()
    rgb_profile.update(count=3, dtype='uint8')
    with rasterio.open(rgb_path, "w", **rgb_profile) as dst:
        for i in range(3):
            dst.write(rgb[:, :, i], i + 1)

    print(f"RGB composite saved: {rgb_path} ({rgb.shape})")
    return rgb, profile


def segment_image(model, device, rgb_image, tile_size=512):
    """
    Run DeepLabV3+ segmentation on the RGB image.
    Uses tiling for large images to avoid memory issues.

    DeepLabV3+ pretrained on COCO has 21 classes. We remap:
    - Classes related to vegetation (potted plant, etc.) -> vegetation
    - Background, person, vehicle, etc. -> built surface
    - We then refine with NDVI

    For better results, we combine DeepLab output with NDVI thresholding.
    """
    h, w = rgb_image.shape[:2]
    segmentation = np.zeros((h, w), dtype=np.uint8)

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print(f"Segmenting image ({h}x{w}) in {tile_size}x{tile_size} tiles...")

    stride = tile_size - 64  # Overlap for edge effects
    total_tiles = ((h - 1) // stride + 1) * ((w - 1) // stride + 1)
    tile_count = 0

    with torch.no_grad():
        for y in range(0, h, stride):
            for x in range(0, w, stride):
                tile_count += 1
                if tile_count % 50 == 0:
                    print(f"  Tile {tile_count}/{total_tiles}")

                # Extract tile
                y_end = min(y + tile_size, h)
                x_end = min(x + tile_size, w)
                tile = rgb_image[y:y_end, x:x_end]

                # Pad if needed
                pad_h = tile_size - tile.shape[0]
                pad_w = tile_size - tile.shape[1]
                if pad_h > 0 or pad_w > 0:
                    tile = np.pad(tile, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')

                # Run model
                input_tensor = transform(Image.fromarray(tile)).unsqueeze(0).to(device)
                output = model(input_tensor)['out'][0]
                pred = output.argmax(0).cpu().numpy()

                # Remove padding
                pred = pred[:y_end - y, :x_end - x]

                # Remap COCO classes to our 5 classes
                remapped = remap_coco_classes(pred)
                segmentation[y:y_end, x:x_end] = remapped

    return segmentation


def remap_coco_classes(coco_pred):
    """
    Remap COCO 21-class predictions to our 5 classes.
    COCO classes:
    0=background, 1=aeroplane, 2=bicycle, 3=bird, 4=boat, 5=bottle,
    6=bus, 7=car, 8=cat, 9=chair, 10=cow, 11=dining table,
    12=dog, 13=horse, 14=motorbike, 15=person, 16=potted plant,
    17=sheep, 18=sofa, 19=train, 20=tv
    """
    result = np.full_like(coco_pred, 2)  # Default: built_surface

    # Vegetation-related
    result[coco_pred == 16] = 1  # potted plant -> vegetation

    # Background (ambiguous - will be resolved by NDVI)
    result[coco_pred == 0] = 0  # background

    return result


def refine_with_ndvi(segmentation, ndvi_path):
    """
    Refine DeepLab segmentation using NDVI values.
    This is the key fusion step: DeepLab gives structure, NDVI gives vegetation accuracy.
    """
    with rasterio.open(ndvi_path) as src:
        ndvi = src.read(1)

    # Resize NDVI to match segmentation if needed
    if ndvi.shape != segmentation.shape:
        from skimage.transform import resize
        ndvi = resize(ndvi, segmentation.shape, preserve_range=True)

    refined = segmentation.copy()

    # High NDVI -> vegetation regardless of DeepLab
    refined[ndvi > 0.35] = 1  # vegetation

    # Medium NDVI + background -> grass/sparse vegetation
    refined[(ndvi > 0.15) & (ndvi <= 0.35) & (segmentation == 0)] = 1

    # Very low NDVI + background -> bare ground or built
    refined[(ndvi < 0.1) & (segmentation == 0)] = 2  # built surface

    # Negative NDVI -> water
    refined[ndvi < -0.1] = 4  # water

    return refined


def run_segmentation():
    """Full segmentation pipeline."""
    # 1. Load model
    model, device = load_deeplabv3()

    # 2. Create RGB composite
    rgb, profile = create_rgb_image(DATA_PROCESSED)

    # 3. Run DeepLab segmentation
    raw_seg = segment_image(model, device, rgb)

    # 4. Refine with NDVI
    ndvi_path = os.path.join(DATA_PROCESSED, "ndvi.tif")
    if os.path.exists(ndvi_path):
        print("Refining segmentation with NDVI...")
        final_seg = refine_with_ndvi(raw_seg, ndvi_path)
    else:
        print("WARNING: No NDVI found. Using raw DeepLab output.")
        final_seg = raw_seg

    # 5. Save segmentation mask
    output_path = os.path.join(DATA_PROCESSED, "segmentation.tif")
    seg_profile = profile.copy()
    seg_profile.update(dtype='uint8', count=1, nodata=255)
    with rasterio.open(output_path, "w", **seg_profile) as dst:
        dst.write(final_seg, 1)

    # 6. Print statistics
    total = final_seg.size
    for cls_id, cls_name in CLASSES.items():
        count = (final_seg == cls_id).sum()
        pct = count / total * 100
        print(f"  {cls_name}: {pct:.1f}%")

    print(f"\nSegmentation saved: {output_path}")
    return output_path


# FALLBACK: If DeepLabV3+ fails or is too slow, use pure NDVI-based segmentation
def run_ndvi_segmentation():
    """
    Simple threshold-based segmentation using only NDVI.
    Use this if DeepLabV3+ has issues.
    """
    ndvi_path = os.path.join(DATA_PROCESSED, "ndvi.tif")

    with rasterio.open(ndvi_path) as src:
        ndvi = src.read(1)
        profile = src.profile.copy()

    seg = np.zeros_like(ndvi, dtype=np.uint8)

    seg[ndvi < -0.1] = 4   # water
    seg[(ndvi >= -0.1) & (ndvi < 0.1)] = 2   # built surface
    seg[(ndvi >= 0.1) & (ndvi < 0.2)] = 3    # bare ground
    seg[(ndvi >= 0.2) & (ndvi < 0.4)] = 1    # sparse vegetation
    seg[ndvi >= 0.4] = 1                       # dense vegetation (trees)

    output_path = os.path.join(DATA_PROCESSED, "segmentation.tif")
    profile.update(dtype='uint8', count=1, nodata=255)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(seg, 1)

    total = seg.size
    for cls_id, cls_name in CLASSES.items():
        count = (seg == cls_id).sum()
        pct = count / total * 100
        print(f"  {cls_name}: {pct:.1f}%")

    print(f"\nNDVI-based segmentation saved: {output_path}")
    return output_path


if __name__ == "__main__":
    try:
        run_segmentation()
    except Exception as e:
        print(f"DeepLabV3+ failed: {e}")
        print("Falling back to NDVI-based segmentation...")
        run_ndvi_segmentation()
```

### Done when:
- `data/processed/segmentation.tif` exists
- Each pixel has a class value (0-4)
- Class distribution is printed and makes sense for Pune (expect ~15-25% vegetation, ~50-60% built)

---

# PHASE 4: DATA FUSION & SCORING

---

## TICKET P4-01: Aggregate All Layers Per Zone

**Priority:** CRITICAL
**Estimate:** 30 minutes
**Depends on:** P2-02, P2-03, P3-01, P1-04, P1-05, P1-06

### What to do:
For each ward/zone polygon, compute zonal statistics from all raster layers.

### Create `src/socioeconomic.py`:

```python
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
        if "WARD_NO" in zones.columns:
            zones["zone_id"] = zones["WARD_NO"]
        elif "name" in zones.columns:
            zones["zone_id"] = zones["name"]
        else:
            zones["zone_id"] = [f"ZONE_{i}" for i in range(len(zones))]

    if "zone_name" not in zones.columns:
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
        zones.to_crs(GEO_CRS),  # rasterstats expects lat/lon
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
        zones.to_crs(GEO_CRS),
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
```

### Done when:
- `data/processed/zones_with_stats.geojson` exists
- Each zone has: ndvi_mean, lst_mean, population_sum, nightlight_mean, vegetation_pct, built_pct, water_access, area_km2

---

## TICKET P4-02: Compute Tree Planting Impact Score

**Priority:** CRITICAL
**Estimate:** 20 minutes
**Depends on:** P4-01

### What to do:
Compute the weighted Tree Planting Impact Score per zone.

### Create `src/scoring.py`:

```python
"""
Tree Planting Impact Score computation.
Combines NDVI deficit, LST excess, vulnerability, population, and built-up ratio
into a single priority score per zone.
"""
import os
import numpy as np
import geopandas as gpd
from src.config import DATA_PROCESSED, WEIGHTS


def normalize_column(series, invert=False):
    """Normalize a pandas Series to 0-1 range. Handles NaN."""
    valid = series.dropna()
    if len(valid) == 0 or valid.max() == valid.min():
        return series.fillna(0.5)

    normalized = (series - valid.min()) / (valid.max() - valid.min())

    if invert:
        normalized = 1.0 - normalized

    return normalized.fillna(0.5)  # NaN gets middle score


def compute_scores(zones_gdf=None):
    """
    Compute Tree Planting Impact Score for each zone.

    Score = w1 * NDVI_deficit + w2 * LST_excess + w3 * Vulnerability
            + w4 * Population_density + w5 * Built_up_ratio

    Higher score = higher priority for tree planting.
    """
    if zones_gdf is None:
        input_path = os.path.join(DATA_PROCESSED, "zones_with_stats.geojson")
        zones = gpd.read_file(input_path)
    else:
        zones = zones_gdf.copy()

    print("=== Computing Tree Planting Impact Scores ===\n")

    # 1. NDVI deficit (low NDVI = high deficit = high priority)
    zones["ndvi_deficit_score"] = normalize_column(zones["ndvi_mean"], invert=True)
    print(f"NDVI deficit: mean={zones['ndvi_deficit_score'].mean():.3f}")

    # 2. LST excess (high temperature = high priority)
    zones["lst_excess_score"] = normalize_column(zones["lst_mean"])
    print(f"LST excess: mean={zones['lst_excess_score'].mean():.3f}")

    # 3. Vulnerability (low nightlight = low economic activity = high vulnerability)
    # If nightlight data exists, use it; otherwise use built_pct as proxy
    if "nightlight_mean" in zones.columns and zones["nightlight_mean"].notna().any():
        zones["vulnerability_score"] = normalize_column(zones["nightlight_mean"], invert=True)
    else:
        # Higher built-up % with low vegetation = more vulnerable
        zones["vulnerability_score"] = normalize_column(zones["built_pct"])
    print(f"Vulnerability: mean={zones['vulnerability_score'].mean():.3f}")

    # 4. Population density (more people = higher impact per tree)
    if "population_sum" in zones.columns and zones["population_sum"].notna().any():
        zones["pop_density"] = zones["population_sum"] / zones["area_km2"].clip(lower=0.001)
        zones["population_score"] = normalize_column(zones["pop_density"])
    else:
        zones["population_score"] = 0.5  # Default middle score
    print(f"Population: mean={zones['population_score'].mean():.3f}")

    # 5. Built-up ratio (more concrete = more need for trees)
    zones["built_up_score"] = normalize_column(zones["built_pct"])
    print(f"Built-up ratio: mean={zones['built_up_score'].mean():.3f}")

    # 6. Weighted combination
    zones["impact_score"] = (
        WEIGHTS["ndvi_deficit"] * zones["ndvi_deficit_score"]
        + WEIGHTS["lst_excess"] * zones["lst_excess_score"]
        + WEIGHTS["vulnerability"] * zones["vulnerability_score"]
        + WEIGHTS["population_density"] * zones["population_score"]
        + WEIGHTS["built_up_ratio"] * zones["built_up_score"]
    )

    # Normalize final score to 0-1
    zones["impact_score"] = normalize_column(zones["impact_score"])

    # 7. Estimate trees needed per zone (based on area and current vegetation)
    # Rough estimate: 1 tree per 100m2 of non-vegetated area
    veg_fraction = zones["vegetation_pct"].fillna(20) / 100
    zone_area_m2 = zones["area_km2"] * 1e6
    zones["trees_needed"] = ((1 - veg_fraction) * zone_area_m2 / 100).astype(int).clip(lower=1)

    # 8. Rank
    zones["rank"] = zones["impact_score"].rank(ascending=False, method="min").astype(int)

    # Save
    output_path = os.path.join(DATA_PROCESSED, "zones_scored.geojson")
    zones.to_file(output_path, driver="GeoJSON")

    print(f"\n--- Top 10 Priority Zones ---")
    top10 = zones.nlargest(10, "impact_score")
    for _, row in top10.iterrows():
        print(f"  #{int(row['rank'])} {row['zone_name']}: "
              f"Score={row['impact_score']:.3f}, "
              f"NDVI={row.get('ndvi_mean', 'N/A')}, "
              f"Trees needed={int(row['trees_needed'])}")

    print(f"\nScored zones saved: {output_path}")
    return zones


if __name__ == "__main__":
    compute_scores()
```

### Done when:
- `data/processed/zones_scored.geojson` exists
- Each zone has `impact_score` (0-1), `rank`, and `trees_needed`
- Top 10 printed and makes sense

---

# PHASE 5: OPTIMIZATION

---

## TICKET P5-01: Knapsack Budget Optimization

**Priority:** CRITICAL
**Estimate:** 20 minutes
**Depends on:** P4-02

### What to do:
Given a tree planting budget (e.g., 500 trees), select the combination of zones that maximizes total impact score.

### Create `src/optimizer.py`:

```python
"""
Budget-constrained optimization using Knapsack algorithm.
Selects optimal zones for tree planting within budget and water constraints.
"""
import os
import numpy as np
import geopandas as gpd
from pulp import LpMaximize, LpProblem, LpVariable, lpSum, value, PULP_CBC_CMD
from src.config import DATA_PROCESSED, DEFAULT_TREE_BUDGET


def optimize_knapsack(zones_gdf=None, budget=None):
    """
    0/1 Knapsack optimization: select zones to maximize total impact
    within a tree budget constraint.

    Each zone is either selected (1) or not (0).
    Constraint: sum of trees_needed for selected zones <= budget.
    Objective: maximize sum of impact_score for selected zones.
    """
    if zones_gdf is None:
        input_path = os.path.join(DATA_PROCESSED, "zones_scored.geojson")
        zones = gpd.read_file(input_path)
    else:
        zones = zones_gdf.copy()

    if budget is None:
        budget = DEFAULT_TREE_BUDGET

    print(f"=== Knapsack Optimization ===")
    print(f"Budget: {budget} trees")
    print(f"Zones available: {len(zones)}")

    # Filter 1: Remove zones without water access
    feasible = zones[zones["water_access"] == True].copy()
    filtered_out = len(zones) - len(feasible)
    print(f"After water filter: {len(feasible)} zones ({filtered_out} removed)")

    if len(feasible) == 0:
        print("ERROR: No feasible zones after filtering!")
        return zones, []

    # Filter 2: Remove zones that need more trees than entire budget
    feasible = feasible[feasible["trees_needed"] <= budget].copy()
    print(f"After size filter: {len(feasible)} zones")

    # Setup optimization problem
    prob = LpProblem("TreePlanting", LpMaximize)

    # Decision variables: binary (select or not)
    zone_indices = list(feasible.index)
    x = LpVariable.dicts("zone", zone_indices, cat="Binary")

    # Objective: maximize total impact score
    prob += lpSum([
        feasible.loc[i, "impact_score"] * x[i]
        for i in zone_indices
    ]), "TotalImpact"

    # Constraint: total trees <= budget
    prob += lpSum([
        feasible.loc[i, "trees_needed"] * x[i]
        for i in zone_indices
    ]) <= budget, "BudgetLimit"

    # Solve
    prob.solve(PULP_CBC_CMD(msg=0))

    # Extract results
    selected_indices = [i for i in zone_indices if value(x[i]) == 1]
    selected = feasible.loc[selected_indices].copy()

    total_trees = selected["trees_needed"].sum()
    total_impact = selected["impact_score"].sum()
    avg_impact = selected["impact_score"].mean() if len(selected) > 0 else 0

    print(f"\n--- Optimization Results ---")
    print(f"Zones selected: {len(selected)}")
    print(f"Trees allocated: {total_trees} / {budget}")
    print(f"Budget utilization: {total_trees / budget * 100:.1f}%")
    print(f"Total impact score: {total_impact:.3f}")
    print(f"Average impact per zone: {avg_impact:.3f}")

    # Mark selected zones
    zones["selected"] = False
    zones.loc[selected_indices, "selected"] = True
    zones["trees_allocated"] = 0
    zones.loc[selected_indices, "trees_allocated"] = feasible.loc[selected_indices, "trees_needed"]

    # Save
    output_path = os.path.join(DATA_PROCESSED, "zones_optimized.geojson")
    zones.to_file(output_path, driver="GeoJSON")

    print(f"\n--- Selected Zones ---")
    for _, row in selected.nlargest(10, "impact_score").iterrows():
        print(f"  {row['zone_name']}: Score={row['impact_score']:.3f}, "
              f"Trees={int(row['trees_needed'])}, Water={row['water_access']}")

    print(f"\nOptimized zones saved: {output_path}")
    return zones, selected_indices


def greedy_optimize(zones_gdf=None, budget=None):
    """
    Greedy approximation (faster, for real-time dashboard use).
    Sort by impact_score/trees_needed ratio, pick greedily.
    """
    if zones_gdf is None:
        input_path = os.path.join(DATA_PROCESSED, "zones_scored.geojson")
        zones = gpd.read_file(input_path)
    else:
        zones = zones_gdf.copy()

    if budget is None:
        budget = DEFAULT_TREE_BUDGET

    # Filter feasible zones
    feasible = zones[(zones["water_access"] == True) &
                     (zones["trees_needed"] <= budget)].copy()

    # Compute ROI ratio
    feasible["roi"] = feasible["impact_score"] / feasible["trees_needed"].clip(lower=1)
    feasible = feasible.sort_values("roi", ascending=False)

    selected = []
    remaining = budget
    for idx, row in feasible.iterrows():
        if row["trees_needed"] <= remaining:
            selected.append(idx)
            remaining -= row["trees_needed"]

    zones["selected"] = False
    zones.loc[selected, "selected"] = True
    zones["trees_allocated"] = 0
    zones.loc[selected, "trees_allocated"] = zones.loc[selected, "trees_needed"]

    return zones, selected


if __name__ == "__main__":
    optimize_knapsack()
```

### Done when:
- `data/processed/zones_optimized.geojson` exists
- Each zone has `selected` (bool) and `trees_allocated` columns
- Total allocated trees <= budget
- Results printed make sense

---

# PHASE 6: INTERACTIVE DASHBOARD

---

## TICKET P6-01: Streamlit Dashboard

**Priority:** CRITICAL
**Estimate:** 60 minutes
**Depends on:** P5-01

### What to do:
Build the interactive geospatial dashboard with Streamlit.

### Create `dashboard/app.py`:

```python
"""
TreeSight Interactive Dashboard
Streamlit + Folium geospatial visualization.

Run with: streamlit run dashboard/app.py
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import geopandas as gpd
import folium
from folium import GeoJson, Choropleth
import streamlit as st
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import PUNE_CENTER, DATA_PROCESSED, DEFAULT_TREE_BUDGET, WEIGHTS
from src.optimizer import greedy_optimize

st.set_page_config(
    page_title="TreeSight - Urban Tree Equity Auditor",
    page_icon="🌳",
    layout="wide",
)


@st.cache_data
def load_data():
    """Load preprocessed zone data."""
    scored_path = os.path.join(DATA_PROCESSED, "zones_scored.geojson")
    if not os.path.exists(scored_path):
        st.error(f"Data not found at {scored_path}. Run the processing pipeline first.")
        st.stop()

    zones = gpd.read_file(scored_path)
    return zones


def create_map(zones, layer="impact_score", show_selected=False):
    """Create a Folium map with the selected layer."""
    m = folium.Map(location=PUNE_CENTER, zoom_start=12, tiles="CartoDB positron")

    # Color mapping
    if layer == "impact_score":
        vmin, vmax = 0, 1
        caption = "Tree Planting Impact Score"
        colormap = "YlOrRd"
    elif layer == "ndvi_mean":
        vmin = zones["ndvi_mean"].min()
        vmax = zones["ndvi_mean"].max()
        caption = "NDVI (Vegetation Index)"
        colormap = "RdYlGn"
    elif layer == "lst_mean":
        vmin = zones["lst_mean"].min()
        vmax = zones["lst_mean"].max()
        caption = "Land Surface Temperature (C)"
        colormap = "YlOrRd"
    elif layer == "vulnerability_score":
        vmin, vmax = 0, 1
        caption = "Vulnerability Index"
        colormap = "YlOrRd"
    else:
        vmin, vmax = 0, 1
        caption = layer
        colormap = "YlOrRd"

    # Add choropleth
    def style_function(feature):
        value = feature["properties"].get(layer, 0)
        if value is None:
            value = 0

        # Normalize to 0-1
        if vmax != vmin:
            norm = (value - vmin) / (vmax - vmin)
        else:
            norm = 0.5

        # Color gradient
        if colormap == "RdYlGn":
            r = int(255 * (1 - norm))
            g = int(200 * norm)
            color = f"#{r:02x}{g:02x}20"
        else:
            r = int(255)
            g = int(255 * (1 - norm))
            color = f"#{r:02x}{g:02x}00"

        # Highlight selected zones
        is_selected = feature["properties"].get("selected", False)
        weight = 3 if is_selected and show_selected else 1
        dash = "5 5" if not is_selected and show_selected else None

        return {
            "fillColor": color,
            "color": "#000" if is_selected and show_selected else "#666",
            "weight": weight,
            "fillOpacity": 0.7,
        }

    def highlight_function(feature):
        return {"weight": 3, "color": "#000", "fillOpacity": 0.9}

    # Add zones to map
    tooltip = folium.GeoJsonTooltip(
        fields=["zone_name", "impact_score", "ndvi_mean", "lst_mean",
                "vegetation_pct", "water_access", "trees_needed"],
        aliases=["Zone:", "Impact Score:", "NDVI:", "Temp (C):",
                 "Vegetation %:", "Water Access:", "Trees Needed:"],
        style="font-size: 12px;",
    )

    # Convert to JSON-safe format
    zones_json = json.loads(zones.to_json())

    GeoJson(
        zones_json,
        style_function=style_function,
        highlight_function=highlight_function,
        tooltip=tooltip,
    ).add_to(m)

    return m


def main():
    # Header
    st.title("TreeSight - Urban Tree Equity Auditor")
    st.markdown("**AI-powered tree planting prioritization for Pune, India**")

    # Load data
    zones = load_data()

    # Sidebar controls
    st.sidebar.header("Controls")

    # Layer selection
    layer = st.sidebar.selectbox(
        "Map Layer",
        ["impact_score", "ndvi_mean", "lst_mean", "vulnerability_score", "vegetation_pct", "built_pct"],
        format_func=lambda x: {
            "impact_score": "Impact Score (Priority)",
            "ndvi_mean": "NDVI (Vegetation Index)",
            "lst_mean": "Surface Temperature",
            "vulnerability_score": "Vulnerability Index",
            "vegetation_pct": "Vegetation Coverage %",
            "built_pct": "Built-up Area %",
        }.get(x, x)
    )

    # Budget slider
    max_trees = int(zones["trees_needed"].sum())
    budget = st.sidebar.slider(
        "Tree Planting Budget",
        min_value=50,
        max_value=min(max_trees, 5000),
        value=DEFAULT_TREE_BUDGET,
        step=50,
    )

    # Run optimization
    if st.sidebar.button("Optimize Planting", type="primary"):
        with st.spinner("Running knapsack optimization..."):
            zones, selected = greedy_optimize(zones, budget)
            st.session_state["optimized_zones"] = zones
            st.session_state["show_selected"] = True
            st.sidebar.success(f"Selected {len(selected)} zones for {budget} trees!")

    show_selected = st.session_state.get("show_selected", False)
    if show_selected and "optimized_zones" in st.session_state:
        zones = st.session_state["optimized_zones"]

    # Main layout
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Pune Canopy & Heat Map")
        m = create_map(zones, layer=layer, show_selected=show_selected)
        st_folium(m, width=None, height=600)

    with col2:
        # Summary stats
        st.subheader("City Overview")
        col_a, col_b = st.columns(2)
        with col_a:
            avg_ndvi = zones["ndvi_mean"].mean()
            st.metric("Avg NDVI", f"{avg_ndvi:.3f}",
                      delta="Low" if avg_ndvi < 0.3 else "OK",
                      delta_color="inverse")
        with col_b:
            avg_lst = zones["lst_mean"].mean()
            st.metric("Avg Temp", f"{avg_lst:.1f}C",
                      delta=f"+{avg_lst - 30:.1f}C above 30C" if avg_lst > 30 else "OK")

        col_c, col_d = st.columns(2)
        with col_c:
            avg_veg = zones["vegetation_pct"].mean()
            st.metric("Avg Green Cover", f"{avg_veg:.1f}%")
        with col_d:
            water_pct = zones["water_access"].mean() * 100
            st.metric("Water Access", f"{water_pct:.0f}%")

        # Top priority zones
        st.subheader("Top Priority Zones")
        if show_selected and "optimized_zones" in st.session_state:
            selected_zones = zones[zones["selected"] == True].nlargest(10, "impact_score")
            display_cols = ["zone_name", "impact_score", "trees_allocated"]
        else:
            selected_zones = zones.nlargest(10, "impact_score")
            display_cols = ["zone_name", "impact_score", "trees_needed"]

        st.dataframe(
            selected_zones[display_cols].reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )

    # Charts section
    st.markdown("---")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Score Distribution")
        fig1 = px.histogram(
            zones, x="impact_score", nbins=30,
            color_discrete_sequence=["#e74c3c"],
            labels={"impact_score": "Impact Score"},
        )
        fig1.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig1, use_container_width=True)

    with chart_col2:
        st.subheader("NDVI vs Temperature")
        fig2 = px.scatter(
            zones, x="ndvi_mean", y="lst_mean",
            color="impact_score",
            size="trees_needed",
            hover_name="zone_name",
            color_continuous_scale="YlOrRd",
            labels={
                "ndvi_mean": "NDVI (Vegetation)",
                "lst_mean": "Surface Temperature (C)",
                "impact_score": "Impact Score",
            },
        )
        fig2.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig2, use_container_width=True)

    # Budget vs Impact curve
    st.subheader("Budget vs Impact Analysis")
    budget_range = range(50, min(max_trees, 3000), 50)
    impacts = []
    zone_counts = []
    for b in budget_range:
        _, sel = greedy_optimize(zones, b)
        opt_zones = zones.loc[sel] if sel else pd.DataFrame()
        impacts.append(opt_zones["impact_score"].sum() if len(opt_zones) > 0 else 0)
        zone_counts.append(len(sel))

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=list(budget_range), y=impacts,
        mode="lines", name="Total Impact",
        line=dict(color="#e74c3c", width=2)
    ))
    fig3.update_layout(
        xaxis_title="Tree Budget",
        yaxis_title="Total Impact Score",
        height=300,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig3, use_container_width=True)

    # Footer
    st.markdown("---")
    st.markdown(
        "**TreeSight** | Built for MIT-WPU Hackathon 2026 | "
        "Data: Sentinel-2, Landsat, WorldPop, OpenStreetMap"
    )


if __name__ == "__main__":
    main()
```

### Done when:
- `streamlit run dashboard/app.py` opens a browser with the full dashboard
- Map shows colored zones for Pune
- Layer toggle works
- Budget slider + Optimize button works
- Charts render
- Click on any zone shows tooltip with stats

---

# PHASE 7: POLISH & DEMO PREP

---

## TICKET P7-01: Run Full Pipeline End-to-End

**Priority:** CRITICAL
**Estimate:** 15 minutes
**Depends on:** All previous tickets

### What to do:
Create a master script that runs the entire pipeline.

### Create `run_pipeline.py` in the project root:

```python
"""
TreeSight - Full Pipeline Runner
Run this to execute everything from data download to dashboard.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.download import download_all
from src.preprocess import preprocess_all
from src.ndvi import compute_ndvi
from src.lst import compute_lst
from src.segmentation import run_segmentation, run_ndvi_segmentation
from src.socioeconomic import aggregate_all
from src.scoring import compute_scores
from src.optimizer import optimize_knapsack


def main():
    print("=" * 70)
    print("  TREESIGHT - Urban Tree Equity Auditor Pipeline")
    print("  Target: Pune, Maharashtra, India")
    print("=" * 70)

    # Step 1: Download data
    print("\n\n>>> STEP 1: DATA DOWNLOAD <<<")
    results = download_all()

    missing = [k for k, v in results.items() if v is None]
    if "sentinel2" in missing:
        print("\nFATAL: Sentinel-2 data is required. Cannot continue.")
        print("Follow the manual download instructions above.")
        return False

    # Step 2: Preprocess
    print("\n\n>>> STEP 2: PREPROCESSING <<<")
    preprocess_all()

    # Step 3: NDVI
    print("\n\n>>> STEP 3: NDVI COMPUTATION <<<")
    compute_ndvi()

    # Step 4: LST
    print("\n\n>>> STEP 4: LST COMPUTATION <<<")
    compute_lst()

    # Step 5: Segmentation
    print("\n\n>>> STEP 5: LAND COVER SEGMENTATION <<<")
    try:
        run_segmentation()
    except Exception as e:
        print(f"DeepLabV3+ failed: {e}")
        print("Using NDVI-based segmentation as fallback...")
        run_ndvi_segmentation()

    # Step 6: Data fusion
    print("\n\n>>> STEP 6: DATA FUSION <<<")
    zones = aggregate_all()

    # Step 7: Scoring
    print("\n\n>>> STEP 7: IMPACT SCORING <<<")
    scored = compute_scores(zones)

    # Step 8: Optimization
    print("\n\n>>> STEP 8: BUDGET OPTIMIZATION <<<")
    optimize_knapsack(scored)

    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE!")
    print("  Run dashboard: streamlit run dashboard/app.py")
    print("=" * 70)

    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
```

### Done when:
- `python run_pipeline.py` executes all steps in order
- All output files exist in `data/processed/`
- Dashboard launches successfully

---

## TICKET P7-02: Add LLM Explainer (Optional, if time permits)

**Priority:** LOW
**Estimate:** 30 minutes
**Depends on:** P6-01

### What to do:
Add an AI chatbot that explains why zones are prioritized. Use Groq free API (Llama 3).

### Instructions for human operator:
> 1. Go to https://console.groq.com/
> 2. Create free account
> 3. Generate an API key
> 4. Tell the AI agent the key

### Add to `dashboard/app.py` (at the bottom, before footer):

```python
    # AI Explainer section
    st.subheader("AI Explainer")
    zone_to_explain = st.selectbox(
        "Select a zone to explain",
        options=zones.nlargest(20, "impact_score")["zone_name"].tolist()
    )

    if st.button("Explain Priority"):
        zone_data = zones[zones["zone_name"] == zone_to_explain].iloc[0]
        prompt = f"""You are a urban planning expert. Explain in 3-4 sentences why this zone
in Pune should be prioritized for tree planting, based on this data:
- NDVI (vegetation index): {zone_data.get('ndvi_mean', 'N/A'):.3f} (lower = less green)
- Surface Temperature: {zone_data.get('lst_mean', 'N/A'):.1f}C
- Vegetation Coverage: {zone_data.get('vegetation_pct', 'N/A'):.1f}%
- Built-up Area: {zone_data.get('built_pct', 'N/A'):.1f}%
- Impact Score: {zone_data['impact_score']:.3f} (out of 1.0)
- Trees Needed: {int(zone_data['trees_needed'])}
- Water Access: {zone_data['water_access']}
Be specific with numbers. Mention health and temperature benefits."""

        # Try Groq first, then fallback to simple template
        try:
            from groq import Groq
            client = Groq(api_key=os.environ.get("GROQ_API_KEY", ""))
            response = client.chat.completions.create(
                model="llama3-8b-8192",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
            )
            st.info(response.choices[0].message.content)
        except Exception:
            # Template-based fallback (no API needed)
            explanation = (
                f"**{zone_to_explain}** has an impact score of {zone_data['impact_score']:.2f}/1.0. "
                f"With only {zone_data.get('vegetation_pct', 0):.1f}% vegetation coverage and "
                f"surface temperatures of {zone_data.get('lst_mean', 35):.1f}C, this area is a "
                f"thermal hotspot with significant canopy deficit. "
                f"Planting {int(zone_data['trees_needed'])} trees here would benefit the dense "
                f"population and could reduce local temperatures by 2-4C."
            )
            st.info(explanation)
```

**Add to requirements.txt:**
```
groq>=0.4.0
```

### Done when:
- Clicking "Explain Priority" shows a natural language explanation
- Works even without API key (template fallback)

---

# QUICK REFERENCE: FULL EXECUTION ORDER

```
1. python -m src.download          # Get all data
2. python -m src.preprocess        # Align and clip
3. python -m src.ndvi              # Compute NDVI
4. python -m src.lst               # Compute LST
5. python -m src.segmentation      # Run DeepLabV3+
6. python -m src.socioeconomic     # Aggregate per zone
7. python -m src.scoring           # Compute impact scores
8. python -m src.optimizer         # Run knapsack
9. streamlit run dashboard/app.py  # Launch dashboard

OR JUST: python run_pipeline.py    # Runs steps 1-8
```

---

# TROUBLESHOOTING

| Problem | Solution |
|---------|----------|
| `pip install` fails for torch | Use `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` for CPU-only |
| Sentinel-2 download fails | Follow manual download instructions in P1-02 Option B |
| DeepLabV3+ out of memory | Reduce `tile_size` to 256 in segmentation.py, or use `run_ndvi_segmentation()` fallback |
| No ward boundaries found | The grid fallback in P1-04 auto-creates ~400 1km grid cells |
| Streamlit won't start | Run from project root: `cd D:\MIT\treesight && streamlit run dashboard/app.py` |
| rasterio CRS errors | Ensure pyproj is installed: `pip install pyproj` |
| All scores are the same | Check that rasters actually cover Pune — print shapes and bounds |

---

# DATA FLOW DIAGRAM

```
Sentinel-2 (B2,B3,B4,B8)──┐
                           ├─→ Preprocess ──→ RGB + NIR aligned
Landsat (B10 thermal) ─────┘                      │
                                                   ├─→ NDVI
                                                   ├─→ LST
                                                   ├─→ DeepLabV3+ Segmentation
                                                   │         │
                                                   │    Refined with NDVI
                                                   │         │
WorldPop (population) ─────────────────────────────┤         │
VIIRS (nightlight) ────────────────────────────────┤         │
OSM (water) ───────────────────────────────────────┤         │
Pune Ward Boundaries ──────────────────────────────┤         │
                                                   │         │
                                                   ▼         ▼
                                            Zonal Statistics
                                            (per ward/zone)
                                                   │
                                                   ▼
                                        Impact Score Computation
                                        (weighted formula)
                                                   │
                                                   ▼
                                        Water Constraint Filter
                                                   │
                                                   ▼
                                        Knapsack Optimization
                                        (budget-constrained)
                                                   │
                                                   ▼
                                        Streamlit Dashboard
                                        (interactive map + charts)
```
