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

    # 7. Estimate trees needed per zone
    # Realistic urban planting: ~25 trees per hectare of plantable area
    # Plantable area = non-vegetated, non-water fraction of zone
    veg_fraction = zones["vegetation_pct"].fillna(20) / 100
    zone_area_ha = zones["area_km2"] * 100  # km2 to hectares
    plantable_ha = zone_area_ha * (1 - veg_fraction) * 0.15  # only 15% of non-veg is actually plantable
    zones["trees_needed"] = (plantable_ha * 25).astype(int).clip(lower=5, upper=500)

    # 8. Rank
    zones["rank"] = zones["impact_score"].rank(ascending=False, method="min").astype(int)

    # Save
    output_path = os.path.join(DATA_PROCESSED, "zones_scored.geojson")
    zones.to_file(output_path, driver="GeoJSON")

    print(f"\n--- Top 10 Priority Zones ---")
    zones["impact_score"] = zones["impact_score"].astype(float)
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
