"""
TreeSight Interactive Dashboard
AI-powered urban tree planting prioritization for Pune, India.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import geopandas as gpd
import folium
from folium import GeoJson
import streamlit as st
from streamlit_folium import st_folium
import plotly.express as px
import plotly.graph_objects as go

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.config import PUNE_CENTER, DATA_PROCESSED, DEFAULT_TREE_BUDGET, WEIGHTS
from src.optimizer import greedy_optimize

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

st.set_page_config(page_title="TreeSight | Dashboard", page_icon="🌳", layout="wide", initial_sidebar_state="expanded")

# Floating pill nav - fixed top center
st.markdown("""
<style>
.pill-nav {
    position: fixed; top: 0.8rem; left: 50%; transform: translateX(-50%); z-index: 9999;
    display: flex; align-items: center; gap: 0.25rem;
    padding: 0.3rem 0.35rem;
    background: rgba(10,14,20,0.75);
    backdrop-filter: blur(20px); -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 50px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.4);
}
.pill-nav a, .pill-nav span {
    font-size: 0.76rem; font-weight: 500; padding: 0.4rem 1rem;
    border-radius: 50px; text-decoration: none; transition: all 0.2s;
}
.pill-nav a { color: #5a6a7a; background: transparent; border: 1px solid transparent; }
.pill-nav a:hover { color: #a8e6cf; background: rgba(168,230,207,0.06); }
.pill-nav span.active {
    color: #a8e6cf; background: rgba(168,230,207,0.1);
    border: 1px solid rgba(168,230,207,0.15);
}
</style>
<div class="pill-nav">
    <a href="/">Home</a>
    <span class="active">Dashboard</span>
    <a href="/Proof_of_Concept">Proof of Concept</a>
</div>
""", unsafe_allow_html=True)

# ── Custom CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
    .stApp { background-color: #0a0e14; }
    .main-header {
        background: linear-gradient(135deg, #0d1f15 0%, #1a3a28 50%, #0d1f15 100%);
        padding: 1.2rem 2rem; border-radius: 12px; margin-bottom: 1.5rem;
        border: 1px solid rgba(168, 230, 207, 0.15);
    }
    .main-header h1 { color: #a8e6cf; font-size: 1.8rem; margin: 0; font-weight: 700; }
    .main-header p { color: #5a9e7a; font-size: 0.85rem; margin: 0.3rem 0 0 0; }
    .metric-card {
        background: linear-gradient(135deg, #111827, #0f1720);
        padding: 1rem; border-radius: 10px;
        border: 1px solid rgba(255,255,255,0.06); text-align: center;
    }
    .metric-card .value { font-size: 1.7rem; font-weight: 700; margin: 0.2rem 0; }
    .metric-card .label { font-size: 0.72rem; color: #5a6a7a; text-transform: uppercase; letter-spacing: 1.2px; }
    .metric-red { color: #ff6b6b; } .metric-green { color: #51cf66; }
    .metric-yellow { color: #ffd43b; } .metric-blue { color: #74c0fc; }
    .zone-item {
        background: #111827; padding: 0.65rem 1rem; border-radius: 8px;
        margin-bottom: 0.4rem; border-left: 3px solid;
        display: flex; justify-content: space-between; align-items: center;
    }
    .zone-critical { border-color: #ff6b6b; } .zone-high { border-color: #ffa94d; } .zone-medium { border-color: #ffd43b; }
    .section-header {
        color: #a8e6cf; font-size: 1rem; font-weight: 600;
        padding-bottom: 0.4rem; border-bottom: 1px solid rgba(168,230,207,0.2); margin-bottom: 0.8rem;
    }
    [data-testid="stSidebar"] { background-color: #080c12; }
    #MainMenu, footer, header { display: none !important; }
    [data-testid="stSidebarNav"] { display: none !important; }
    iframe { border-radius: 10px; border: 1px solid rgba(255,255,255,0.06); }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    scored_path = os.path.join(DATA_PROCESSED, "zones_scored.geojson")
    if not os.path.exists(scored_path):
        st.error(f"Data not found at `{scored_path}`. Run `python run_pipeline.py` first.")
        st.stop()
    zones = gpd.read_file(scored_path)
    numeric_cols = ["impact_score", "ndvi_mean", "lst_mean", "vulnerability_score",
                    "vegetation_pct", "built_pct", "trees_needed", "ndvi_min",
                    "lst_max", "population_sum", "population_mean", "area_km2",
                    "ndvi_deficit_score", "lst_excess_score", "population_score",
                    "built_up_score", "bare_pct"]
    for col in numeric_cols:
        if col in zones.columns:
            zones[col] = pd.to_numeric(zones[col], errors='coerce')
    if "water_access" in zones.columns:
        zones["water_access"] = zones["water_access"].astype(str).str.lower().isin(["true", "1", "yes"])
    return zones


def create_map(zones, layer="impact_score", show_selected=False):
    m = folium.Map(location=PUNE_CENTER, zoom_start=12, tiles="CartoDB dark_matter", control_scale=True)
    folium.TileLayer("CartoDB positron", name="Light").add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri", name="Satellite", max_zoom=19
    ).add_to(m)

    color_configs = {
        "impact_score": {"vmin": 0, "vmax": 1, "palette": "YlOrRd"},
        "ndvi_mean": {"vmin": -0.1, "vmax": 0.7, "palette": "RdYlGn"},
        "lst_mean": {"vmin": 25, "vmax": 45, "palette": "YlOrRd"},
        "vulnerability_score": {"vmin": 0, "vmax": 1, "palette": "YlOrRd"},
        "vegetation_pct": {"vmin": 0, "vmax": 80, "palette": "RdYlGn"},
        "built_pct": {"vmin": 0, "vmax": 100, "palette": "YlOrRd"},
    }
    cfg = color_configs.get(layer, color_configs["impact_score"])
    vmin, vmax = cfg["vmin"], cfg["vmax"]
    if pd.isna(vmin): vmin = 0.0
    if pd.isna(vmax): vmax = 1.0
    if zones[layer].notna().any():
        if layer not in ["impact_score", "vulnerability_score"]:
            actual_min = zones[layer].min()
            actual_max = zones[layer].max()
            if not pd.isna(actual_min): vmin = actual_min
            if not pd.isna(actual_max): vmax = actual_max
    is_green = cfg["palette"] == "RdYlGn"

    def style_fn(feature):
        val = feature["properties"].get(layer, 0)
        try:
            val = float(val)
            if np.isnan(val): val = 0.0
        except: val = 0.0
        norm = max(0, min(1, (val - vmin) / (vmax - vmin) if vmax != vmin else 0.5))
        if is_green:
            r, g, b = (220, int(60+180*norm*2), 60) if norm < 0.5 else (int(220-180*(norm-0.5)*2), 200, 60)
        else:
            r, g, b = (int(60+195*norm*2), 200, 60) if norm < 0.5 else (255, int(200-180*(norm-0.5)*2), 60)
        is_sel = feature["properties"].get("selected", False)
        if isinstance(is_sel, str): is_sel = is_sel.lower() == "true"
        return {"fillColor": f"#{r:02x}{g:02x}{b:02x}",
                "color": "#00ff88" if is_sel and show_selected else "#222",
                "weight": 2.5 if is_sel and show_selected else 0.4, "fillOpacity": 0.75}

    fields, aliases = [], []
    for f, a in {"zone_name":"Zone:","impact_score":"Score:","ndvi_mean":"NDVI:","lst_mean":"Temp:","vegetation_pct":"Veg %:","trees_needed":"Trees:"}.items():
        if f in zones.columns: fields.append(f); aliases.append(a)
    tooltip = folium.GeoJsonTooltip(fields=fields, aliases=aliases,
        style="background:#111827;color:#e2e8f0;border-radius:8px;padding:8px;font-size:12px;")
    GeoJson(json.loads(zones.to_json()), style_function=style_fn,
            highlight_function=lambda f: {"weight":2,"color":"#fff","fillOpacity":0.9},
            tooltip=tooltip).add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    return m


def main():
    st.markdown("""<div class="main-header">
        <h1>TreeSight Dashboard</h1>
        <p>Geospatial Analysis &amp; Optimization Engine | Pune, India</p>
    </div>""", unsafe_allow_html=True)

    zones = load_data()

    with st.sidebar:
        st.markdown("## Controls")
        st.markdown("---")
        layer_options = {k:v for k,v in {"impact_score":"Priority","ndvi_mean":"NDVI","lst_mean":"Temperature","vulnerability_score":"Vulnerability","vegetation_pct":"Green Cover","built_pct":"Built-up"}.items() if k in zones.columns}
        layer = st.selectbox("Map Layer", list(layer_options.keys()), format_func=lambda x: layer_options[x])
        st.markdown("---")
        st.markdown("### Optimization")
        max_trees = int(zones["trees_needed"].sum())
        budget = st.slider("Tree Budget", 50, min(max_trees, 5000), DEFAULT_TREE_BUDGET, 50)
        if st.button("Optimize", type="primary", use_container_width=True):
            with st.spinner("Running knapsack..."):
                opt_zones, selected = greedy_optimize(zones, budget)
                st.session_state["opt_zones"] = opt_zones
                st.session_state["show_sel"] = True
                st.success(f"{len(selected)} zones | {int(opt_zones[opt_zones['selected']==True]['trees_allocated'].sum())} trees")
        show_sel = st.session_state.get("show_sel", False)
        if show_sel and "opt_zones" in st.session_state:
            zones = st.session_state["opt_zones"]
            if st.button("Clear", use_container_width=True):
                st.session_state.pop("opt_zones", None); st.session_state["show_sel"] = False; st.rerun()
        st.markdown("---")
        st.markdown("### Weights")
        for k, v in WEIGHTS.items():
            st.progress(v, text=f"{k.replace('_',' ').title()}: {v:.0%}")

    # Metrics
    m1,m2,m3,m4,m5 = st.columns(5)
    avg_ndvi = zones["ndvi_mean"].mean()
    avg_lst = zones["lst_mean"].mean()
    avg_veg = zones["vegetation_pct"].mean() if "vegetation_pct" in zones.columns else 0
    water_pct = zones["water_access"].mean()*100 if "water_access" in zones.columns else 0
    critical = (zones["impact_score"]>0.7).sum()
    for col, label, val, fmt, color_fn in [
        (m1,"Avg NDVI",avg_ndvi,".3f",lambda v:"metric-red" if v<0.25 else "metric-yellow" if v<0.4 else "metric-green"),
        (m2,"Surface Temp",avg_lst,".1f",lambda v:"metric-red" if v>38 else "metric-yellow" if v>33 else "metric-green"),
        (m3,"Green Cover",avg_veg,".1f",lambda v:"metric-red" if v<20 else "metric-yellow" if v<35 else "metric-green"),
        (m4,"Water Access",water_pct,".0f",lambda v:"metric-blue"),
        (m5,"Critical Zones",critical,"d",lambda v:"metric-red"),
    ]:
        suffix = "&deg;C" if "Temp" in label else "%" if label in ["Green Cover","Water Access"] else ""
        with col:
            st.markdown(f'<div class="metric-card"><div class="label">{label}</div><div class="value {color_fn(val)}">{val:{fmt}}{suffix}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_map, col_panel = st.columns([2.5, 1])

    with col_map:
        st.markdown('<div class="section-header">Pune Urban Canopy</div>', unsafe_allow_html=True)
        st_folium(create_map(zones, layer, show_sel), width=None, height=520, returned_objects=[])

    with col_panel:
        header = "Optimized Zones" if show_sel and "opt_zones" in st.session_state else "Top Priority"
        st.markdown(f'<div class="section-header">{header}</div>', unsafe_allow_html=True)
        sel = (zones[zones["selected"]==True].nlargest(15,"impact_score") if show_sel and "opt_zones" in st.session_state
               else zones.nlargest(15,"impact_score"))
        for _,row in sel.iterrows():
            s = row["impact_score"]
            cls = "zone-critical" if s>0.7 else "zone-high" if s>0.4 else "zone-medium"
            badge = "CRITICAL" if s>0.7 else "HIGH" if s>0.4 else "MOD"
            name = row["zone_name"]
            if "(" in name and name.endswith(")"): name = name[:name.rfind("(")].strip()
            trees = int(row.get("trees_allocated", row["trees_needed"]))
            st.markdown(f'<div class="zone-item {cls}"><div><div style="font-weight:600;color:#e2e8f0;font-size:0.85rem">{name}</div><div style="color:#5a6a7a;font-size:0.72rem">Score: {s:.3f} | Trees: {trees}</div></div><div style="background:rgba(255,255,255,0.08);padding:2px 6px;border-radius:4px;font-size:0.65rem;font-weight:700;color:#ccc">{badge}</div></div>', unsafe_allow_html=True)

    # Charts
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">Analytics</div>', unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    chart_layout = dict(height=280, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                        font_color="#5a6a7a", title_font_color="#a8e6cf", margin=dict(l=15,r=15,t=35,b=15),
                        xaxis=dict(gridcolor="rgba(255,255,255,0.03)"), yaxis=dict(gridcolor="rgba(255,255,255,0.03)"))
    with c1:
        fig = px.histogram(zones, x="impact_score", nbins=30, color_discrete_sequence=["#ff6b6b"], title="Score Distribution")
        fig.update_layout(**chart_layout); st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.scatter(zones, x="ndvi_mean", y="lst_mean", color="impact_score", size="trees_needed",
                         hover_name="zone_name", color_continuous_scale=["#51cf66","#ffd43b","#ff6b6b"], title="NDVI vs Temperature")
        fig.update_layout(**chart_layout); st.plotly_chart(fig, use_container_width=True)
    with c3:
        if "vegetation_pct" in zones.columns:
            veg=zones["vegetation_pct"].mean(); built=zones["built_pct"].mean()
            bare=zones["bare_pct"].mean() if "bare_pct" in zones.columns else max(0,100-veg-built)
            fig = go.Figure(data=[go.Pie(labels=["Vegetation","Built-up","Bare","Water"],
                values=[veg,built,max(0,bare),max(0,100-veg-built-bare)],
                marker_colors=["#51cf66","#868e96","#ffd43b","#74c0fc"], hole=0.55, textfont_color="#ccc")])
            fig.update_layout(title="Land Cover", **{k:v for k,v in chart_layout.items() if k not in ['xaxis','yaxis']},
                              legend=dict(font_color="#5a6a7a"))
            st.plotly_chart(fig, use_container_width=True)

    # AI Explainer
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">AI Zone Explainer</div>', unsafe_allow_html=True)
    e1,e2 = st.columns([1,2])
    with e1:
        zone_name = st.selectbox("Zone", zones.nlargest(20,"impact_score")["zone_name"].tolist(), label_visibility="collapsed")
        explain = st.button("Explain", type="primary", use_container_width=True)
    with e2:
        if explain and zone_name:
            zd = zones[zones["zone_name"]==zone_name].iloc[0]
            name = zone_name
            if "(" in name and name.endswith(")"): name = name[:name.rfind("(")].strip()

            ndvi_val = float(zd.get('ndvi_mean', 0))
            lst_val = float(zd.get('lst_mean', 35))
            veg_val = float(zd.get('vegetation_pct', 0))
            built_val = float(zd.get('built_pct', 0))
            score_val = float(zd['impact_score'])
            trees_val = int(zd['trees_needed'])
            water_val = zd.get('water_access', True)

            prompt = f"""You are an urban forestry and environmental planning expert specializing in Indian cities.
Analyze this zone in Pune and write ONE clear paragraph (5-6 sentences) covering:

1. WHY this zone urgently needs tree planting (use the exact data numbers below)
2. The environmental and health impact on residents (heat stress, air quality, respiratory issues)
3. SPECIFIC tree species suited for this zone's conditions in Pune's climate. Choose from these based on the data:
   - High built-up (>50%), narrow streets: Peltophorum pterocarpum (Copper Pod), Millingtonia hortensis (Indian Cork Tree), Bauhinia variegata (Kachnar) - these have narrow canopies, tolerate pollution
   - Heat island areas (temp >30C): Ficus religiosa (Peepal), Azadirachta indica (Neem), Terminalia arjuna (Arjun) - deep roots, massive shade canopy, drought tolerant
   - Low vegetation (<15%): Albizia lebbeck (Siris), Cassia fistula (Amaltas), Dalbergia sissoo (Shisham) - fast growing, nitrogen fixing, establish canopy quickly
   - Near water sources: Ficus benghalensis (Banyan), Syzygium cumini (Jamun), Pongamia pinnata (Karanj) - thrive with moisture

Zone: {name}, Pune
Satellite Data:
- NDVI: {ndvi_val:.3f} (vegetation index, lower = less green cover)
- Surface Temperature: {lst_val:.1f}C (from Landsat thermal)
- Vegetation Coverage: {veg_val:.1f}%
- Built-up Area: {built_val:.1f}%
- Impact Score: {score_val:.2f}/1.0
- Trees Recommended: {trees_val}
- Water Infrastructure: {'Available within 500m' if water_val else 'Limited'}

Write naturally, be specific with the data numbers, recommend 2-3 specific tree species with their benefits. Do NOT use generic phrases. Do NOT mention paddy or agricultural crops. This is an URBAN area."""

            try:
                from groq import Groq
                client = Groq(api_key=GROQ_API_KEY)
                with st.spinner("Analyzing zone..."):
                    resp = client.chat.completions.create(
                        model="llama3-8b-8192",
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=400,
                        temperature=0.7,
                    )
                    st.markdown(f"""<div style="background:rgba(168,230,207,0.06); border:1px solid rgba(168,230,207,0.12);
                        border-radius:10px; padding:1rem 1.2rem; color:#c0d0dd; font-size:0.85rem; line-height:1.65;">
                        <div style="color:#a8e6cf; font-weight:600; margin-bottom:0.4rem;">Analysis: {name}</div>
                        {resp.choices[0].message.content}
                    </div>""", unsafe_allow_html=True)
            except Exception as ex:
                # Fallback without API
                if built_val > 50:
                    species = "Peltophorum pterocarpum (Copper Pod) for its pollution tolerance and golden canopy, Azadirachta indica (Neem) for its air-purifying properties"
                elif lst_val > 30:
                    species = "Ficus religiosa (Peepal) for massive shade coverage, Terminalia arjuna (Arjun) for heat resilience and deep root systems"
                else:
                    species = "Albizia lebbeck (Siris) for rapid canopy establishment, Cassia fistula (Amaltas) for nitrogen-fixing and fast growth"

                severity = "critically underserved" if score_val > 0.7 else "significantly lacking" if score_val > 0.4 else "moderately deficient"
                st.markdown(f"""<div style="background:rgba(168,230,207,0.06); border:1px solid rgba(168,230,207,0.12);
                    border-radius:10px; padding:1rem 1.2rem; color:#c0d0dd; font-size:0.85rem; line-height:1.65;">
                    <div style="color:#a8e6cf; font-weight:600; margin-bottom:0.4rem;">Analysis: {name}</div>
                    {name} is {severity} in urban tree canopy with an impact score of {score_val:.2f}/1.0.
                    Satellite analysis reveals an NDVI of just {ndvi_val:.3f} with only {veg_val:.1f}% vegetation coverage,
                    while {built_val:.1f}% of the zone is built-up concrete and asphalt driving surface temperatures to {lst_val:.1f}C.
                    This heat island effect directly impacts resident health through heat stress, poor air quality, and elevated
                    respiratory risks. We recommend planting approximately {trees_val} trees, prioritizing {species}.
                    {'Municipal water infrastructure within 500m supports irrigation for sapling establishment.' if water_val
                     else 'Water access needs to be established for sapling survival.'}
                </div>""", unsafe_allow_html=True)

main()
