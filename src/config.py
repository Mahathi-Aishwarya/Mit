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
