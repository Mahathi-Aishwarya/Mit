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
    
    # Ensure columns are numeric
    numeric_cols = ["impact_score", "ndvi_mean", "lst_mean", "vulnerability_score", "vegetation_pct", "built_pct", "trees_needed"]
    for col in numeric_cols:
        if col in zones.columns:
            zones[col] = pd.to_numeric(zones[col], errors='coerce')
            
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

    # Failsafe for vmin/vmax being NaN due to empty or invalid data
    if pd.isna(vmin) or pd.isna(vmax):
        vmin, vmax = 0.0, 1.0

    # Add choropleth
    def style_function(feature):
        value = feature["properties"].get(layer, 0)
        try:
            value = float(value)
            if np.isnan(value):
                value = 0.0
        except (ValueError, TypeError):
            value = 0.0

        # Normalize to 0-1
        if vmax != vmin and vmax is not None and vmin is not None:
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

    # Footer
    st.markdown("---")
    st.markdown(
        "**TreeSight** | Built for MIT-WPU Hackathon 2026 | "
        "Data: Sentinel-2, Landsat, WorldPop, OpenStreetMap"
    )


if __name__ == "__main__":
    main()
