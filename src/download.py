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
        datetime="2024-01-01/2025-12-31",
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
        datetime="2024-01-01/2025-12-31",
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
