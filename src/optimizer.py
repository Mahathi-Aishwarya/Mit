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
        
    zones["impact_score"] = zones["impact_score"].astype(float)
    zones["trees_needed"] = zones["trees_needed"].astype(int)

    print(f"=== Knapsack Optimization ===")
    print(f"Budget: {budget} trees")
    print(f"Zones available: {len(zones)}")

    # Filter 1: Remove zones without water access
    feasible = zones[zones["water_access"].astype(bool) == True].copy()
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

    zones["impact_score"] = zones["impact_score"].astype(float)
    zones["trees_needed"] = zones["trees_needed"].astype(int)

    # Filter feasible zones
    feasible = zones[(zones["water_access"].astype(bool) == True) &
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
