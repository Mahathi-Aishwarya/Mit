"""
TreeSight - Proof of Concept
Shows raw satellite data processing: RGB composite, NDVI, LST, Segmentation
"""
import os
import sys
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.config import DATA_PROCESSED, PUNE_CENTER

st.set_page_config(page_title="TreeSight | Proof of Concept", page_icon="🌳", layout="wide")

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
    <a href="/Dashboard">Dashboard</a>
    <span class="active">Proof of Concept</span>
</div>
""", unsafe_allow_html=True)

st.markdown("""<style>
    .stApp { background-color: #0a0e14; }
    #MainMenu, footer, header { display: none !important; }
    [data-testid="stSidebar"] { display: none !important; }
    [data-testid="stSidebarNav"] { display: none !important; }
    [data-testid="collapsedControl"] { display: none !important; }
    .poc-header {
        background: linear-gradient(135deg, #0d1f15 0%, #1a3a28 50%, #0d1f15 100%);
        padding: 1.2rem 2rem; border-radius: 12px; margin-bottom: 1.5rem;
        border: 1px solid rgba(168,230,207,0.15);
    }
    .poc-header h1 { color: #a8e6cf; font-size: 1.8rem; margin: 0; font-weight: 700; }
    .poc-header p { color: #5a9e7a; font-size: 0.85rem; margin: 0.3rem 0 0 0; }
    .layer-card {
        background: #111827; border-radius: 12px; padding: 1.2rem;
        border: 1px solid rgba(255,255,255,0.06); margin-bottom: 1rem;
    }
    .layer-card h3 { color: #a8e6cf; font-size: 1rem; margin: 0 0 0.3rem 0; }
    .layer-card .desc { color: #5a6a7a; font-size: 0.8rem; line-height: 1.5; }
    .formula { background: #0d1117; padding: 0.6rem 1rem; border-radius: 8px;
        font-family: monospace; color: #a8e6cf; font-size: 0.85rem; margin: 0.5rem 0;
        border: 1px solid rgba(168,230,207,0.1); }
    .pipeline-step {
        display: flex; align-items: center; gap: 0.8rem; padding: 0.6rem 0;
        border-bottom: 1px solid rgba(255,255,255,0.04);
    }
    .step-num {
        background: rgba(168,230,207,0.1); color: #a8e6cf; width: 28px; height: 28px;
        border-radius: 50%; display: flex; align-items: center; justify-content: center;
        font-size: 0.75rem; font-weight: 700; flex-shrink: 0;
    }
    .step-text { color: #8899aa; font-size: 0.85rem; }
    .step-text b { color: #e2e8f0; }
    .stat-box {
        background: rgba(168,230,207,0.05); border: 1px solid rgba(168,230,207,0.1);
        border-radius: 8px; padding: 0.8rem; text-align: center;
    }
    .stat-box .val { font-size: 1.4rem; font-weight: 700; color: #a8e6cf; }
    .stat-box .lbl { font-size: 0.7rem; color: #5a6a7a; text-transform: uppercase; letter-spacing: 1px; }
    #MainMenu, footer, header { visibility: hidden; }
</style>""", unsafe_allow_html=True)


@st.cache_data
def load_raster_sample(path, sample_size=500):
    """Load a downsampled raster for visualization."""
    try:
        import rasterio
        with rasterio.open(path) as src:
            # Read at reduced resolution
            step = max(1, src.height // sample_size)
            data = src.read(1, out_shape=(src.height // step, src.width // step))
            return data
    except Exception as e:
        return None


@st.cache_data
def load_rgb_sample(sample_size=500):
    """Load RGB composite."""
    try:
        import rasterio
        bands = {}
        for color in ["red", "green", "blue"]:
            path = os.path.join(DATA_PROCESSED, f"sentinel2_{color}.tif")
            with rasterio.open(path) as src:
                step = max(1, src.height // sample_size)
                bands[color] = src.read(1, out_shape=(src.height // step, src.width // step)).astype(np.float32)

        # Normalize each band
        for color in bands:
            b = bands[color]
            valid = b[b > 0]
            if len(valid) > 0:
                p2, p98 = np.percentile(valid, [2, 98])
                bands[color] = np.clip((b - p2) / (p98 - p2), 0, 1)

        return bands
    except:
        return None


def main():
    st.markdown("""<div class="poc-header">
        <h1>Satellite Data Processing Pipeline</h1>
        <p>Proof of Concept | Real Sentinel-2 &amp; Landsat imagery for Pune, India</p>
    </div>""", unsafe_allow_html=True)

    # Pipeline overview
    st.markdown("""
    <div class="layer-card">
        <h3>Processing Pipeline</h3>
        <div class="pipeline-step"><div class="step-num">1</div><div class="step-text"><b>Sentinel-2 L2A</b> - 4 spectral bands (Blue, Green, Red, NIR) at 10m resolution</div></div>
        <div class="pipeline-step"><div class="step-num">2</div><div class="step-text"><b>Landsat 8</b> - Thermal infrared band at 30m resolution</div></div>
        <div class="pipeline-step"><div class="step-num">3</div><div class="step-text"><b>NDVI Computation</b> - Vegetation index from NIR and Red bands</div></div>
        <div class="pipeline-step"><div class="step-num">4</div><div class="step-text"><b>LST Computation</b> - Surface temperature from thermal band</div></div>
        <div class="pipeline-step"><div class="step-num">5</div><div class="step-text"><b>DeepLabV3+ Segmentation</b> - Pixel-level land cover classification</div></div>
        <div class="pipeline-step"><div class="step-num">6</div><div class="step-text"><b>Data Fusion</b> - Zonal statistics per ward + socioeconomic overlay</div></div>
        <div class="pipeline-step"><div class="step-num">7</div><div class="step-text"><b>Knapsack Optimization</b> - Budget-constrained zone selection</div></div>
    </div>
    """, unsafe_allow_html=True)

    # Load all raster data
    with st.spinner("Loading satellite data..."):
        ndvi = load_raster_sample(os.path.join(DATA_PROCESSED, "ndvi.tif"))
        lst = load_raster_sample(os.path.join(DATA_PROCESSED, "lst.tif"))
        seg = load_raster_sample(os.path.join(DATA_PROCESSED, "segmentation.tif"), sample_size=400)
        rgb = load_rgb_sample()

    # Data stats
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        if ndvi is not None:
            st.markdown(f'<div class="stat-box"><div class="val">{ndvi.shape[0]}x{ndvi.shape[1]}</div><div class="lbl">NDVI Resolution</div></div>', unsafe_allow_html=True)
    with s2:
        if lst is not None:
            valid_lst = lst[~np.isnan(lst) & (lst > 0) & (lst < 60)]
            st.markdown(f'<div class="stat-box"><div class="val">{valid_lst.mean():.1f}C</div><div class="lbl">Mean Surface Temp</div></div>', unsafe_allow_html=True)
    with s3:
        if ndvi is not None:
            valid_ndvi = ndvi[~np.isnan(ndvi)]
            st.markdown(f'<div class="stat-box"><div class="val">{valid_ndvi.mean():.3f}</div><div class="lbl">Mean NDVI</div></div>', unsafe_allow_html=True)
    with s4:
        st.markdown('<div class="stat-box"><div class="val">58</div><div class="lbl">PMC Wards</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Row 1: RGB + NDVI
    c1, c2 = st.columns(2)
    chart_layout = dict(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font_color="#5a6a7a", margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(showticklabels=False, showgrid=False),
        yaxis=dict(showticklabels=False, showgrid=False, scaleanchor="x"),
    )

    with c1:
        st.markdown("""<div class="layer-card">
            <h3>Sentinel-2 RGB Composite</h3>
            <div class="desc">True-color satellite image of Pune from Sentinel-2 L2A (10m resolution). Bands: B4 (Red), B3 (Green), B2 (Blue).</div>
        </div>""", unsafe_allow_html=True)
        if rgb:
            # Create RGB image for plotly
            h, w = rgb["red"].shape
            img = np.stack([rgb["red"], rgb["green"], rgb["blue"]], axis=-1)
            img = (img * 255).astype(np.uint8)
            fig = go.Figure(go.Image(z=img))
            fig.update_layout(title="Pune - True Color", height=400, **chart_layout)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("RGB data not available")

    with c2:
        st.markdown("""<div class="layer-card">
            <h3>NDVI (Normalized Difference Vegetation Index)</h3>
            <div class="formula">NDVI = (NIR - RED) / (NIR + RED)</div>
            <div class="desc">Green = dense vegetation (trees). Yellow = sparse. Red = bare ground/concrete. Water appears dark blue.</div>
        </div>""", unsafe_allow_html=True)
        if ndvi is not None:
            valid = ndvi.copy()
            valid[np.isnan(valid)] = 0
            fig = go.Figure(go.Heatmap(
                z=np.flipud(valid),
                colorscale=[[0, '#8b0000'], [0.2, '#ff4500'], [0.35, '#ffd700'],
                            [0.5, '#9acd32'], [0.7, '#228b22'], [1, '#006400']],
                zmin=-0.2, zmax=0.8,
                colorbar=dict(title=dict(text="NDVI", font=dict(color="#8899aa")), tickfont=dict(color="#8899aa")),
            ))
            fig.update_layout(title="Vegetation Index", height=400, **chart_layout)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("NDVI data not available")

    # Row 2: LST + Segmentation
    c3, c4 = st.columns(2)

    with c3:
        st.markdown("""<div class="layer-card">
            <h3>Land Surface Temperature (LST)</h3>
            <div class="formula">LST = DN x 0.00341802 + 149.0 - 273.15 (Kelvin to Celsius)</div>
            <div class="desc">Derived from Landsat 8 thermal infrared band. Red = heat islands (concrete, asphalt). Blue = cooler vegetated areas.</div>
        </div>""", unsafe_allow_html=True)
        if lst is not None:
            valid_lst = lst.copy()
            valid_lst[(valid_lst < 10) | (valid_lst > 55)] = np.nan
            fig = go.Figure(go.Heatmap(
                z=np.flipud(valid_lst),
                colorscale=[[0, '#0000ff'], [0.3, '#00bfff'], [0.5, '#ffff00'],
                            [0.7, '#ff8c00'], [1, '#ff0000']],
                zmin=20, zmax=45,
                colorbar=dict(title=dict(text="Temp (C)", font=dict(color="#8899aa")), tickfont=dict(color="#8899aa")),
            ))
            fig.update_layout(title="Surface Temperature", height=400, **chart_layout)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("LST data not available")

    with c4:
        st.markdown("""<div class="layer-card">
            <h3>Land Cover Segmentation (DeepLabV3+)</h3>
            <div class="desc">AI-powered pixel-level classification. Green = vegetation/trees. Gray = built-up (buildings, roads). Yellow = bare ground. Blue = water bodies.</div>
        </div>""", unsafe_allow_html=True)
        if seg is not None:
            # Map classes to colors
            # 0=background, 1=vegetation, 2=built, 3=bare, 4=water
            h, w = seg.shape
            color_map = np.zeros((h, w, 3), dtype=np.uint8)
            color_map[seg == 0] = [30, 30, 30]     # background - dark
            color_map[seg == 1] = [81, 207, 102]    # vegetation - green
            color_map[seg == 2] = [134, 142, 150]   # built - gray
            color_map[seg == 3] = [255, 212, 59]    # bare - yellow
            color_map[seg == 4] = [116, 192, 252]   # water - blue

            fig = go.Figure(go.Image(z=np.flipud(color_map)))
            fig.update_layout(title="Land Cover Classification", height=400, **chart_layout)
            st.plotly_chart(fig, use_container_width=True)

            # Class distribution
            total = seg.size
            classes = {"Vegetation": (seg==1).sum(), "Built-up": (seg==2).sum(),
                      "Bare Ground": (seg==3).sum(), "Water": (seg==4).sum()}
            st.markdown("**Class Distribution:**")
            for name, count in classes.items():
                pct = count / total * 100
                st.progress(pct / 100, text=f"{name}: {pct:.1f}%")
        else:
            st.warning("Segmentation data not available")

    # Scoring formula explanation
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""<div class="layer-card">
        <h3>Impact Score Formula</h3>
        <div class="formula">Score = 0.25 x NDVI_deficit + 0.25 x LST_excess + 0.20 x Vulnerability + 0.15 x Population + 0.15 x Built_up</div>
        <div class="desc" style="margin-top:0.5rem">
            Each component is normalized to 0-1. NDVI deficit is inverted (low vegetation = high score).
            LST excess rewards hotter zones. Vulnerability uses nightlight intensity as economic proxy (dim = vulnerable).
            Population density measures how many people benefit. Built-up ratio indicates concrete coverage.
            Zones without water access within 500m are automatically excluded from optimization.
        </div>
    </div>""", unsafe_allow_html=True)

    # Data sources
    st.markdown("""<div class="layer-card">
        <h3>Data Sources</h3>
        <div class="desc">
            <b>Sentinel-2 L2A</b> - European Space Agency, via Microsoft Planetary Computer (10m resolution, 4 bands)<br>
            <b>Landsat 8 Collection 2</b> - USGS, via Planetary Computer (30m thermal infrared)<br>
            <b>WorldPop</b> - Population density 2020, 1km resolution<br>
            <b>VIIRS Nighttime Lights</b> - NOAA/NASA, economic activity proxy<br>
            <b>OpenStreetMap</b> - Water infrastructure (rivers, canals, pipelines)<br>
            <b>DataMeet India</b> - Pune Municipal Corporation ward boundaries (58 electoral wards, 2022)
        </div>
    </div>""", unsafe_allow_html=True)


main()
