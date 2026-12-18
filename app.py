"""Interactive Streamlit Cloud Dashboard for ET0 Monthly Forecasting (PySpark + Databricks)."""

from __future__ import annotations

import calendar
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import streamlit as st

st.set_page_config(
    page_title="ET0 Nile Delta Forecasting | PySpark & Databricks",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path(__file__).resolve().parent / "data"

FEATURES = [
    "longitude",
    "latitude",
    "tmmx",
    "tmmn",
    "pr",
    "vpd",
    "et0_mm",
    "et0_lag1",
    "et0_mean3",
    "et0_lag11",
    "sin_month",
    "cos_month",
]

st.markdown(
    """
    <style>
      .hero-banner {
        background: linear-gradient(135deg, #0F2744 0%, #164E63 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        border-bottom: 4px solid #0D9488;
        color: #FFFFFF;
        margin-bottom: 1.2rem;
      }
      .hero-banner h1 { margin: 0 0 0.35rem 0; font-size: 1.75rem; color: #FFFFFF; }
      .hero-banner p { margin: 0; color: #CBD5E1; font-size: 0.95rem; }
      .badge-row { margin-top: 0.75rem; display: flex; flex-wrap: wrap; gap: 8px; }
      .pill {
        background: rgba(255,255,255,0.12);
        border: 1px solid rgba(255,255,255,0.22);
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.8rem;
        color: #F8FAFC;
      }
      .pill-ok {
        background: rgba(13,148,136,0.45);
        border-color: #5EEAD4;
        font-weight: 600;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_artifacts() -> dict:
    pyspark_summary = json.loads((DATA_DIR / "summary_pyspark.json").read_text(encoding="utf-8"))
    sklearn_summary = json.loads((DATA_DIR / "summary_sklearn.json").read_text(encoding="utf-8"))
    experiment_meta = json.loads((DATA_DIR / "experiment.json").read_text(encoding="utf-8"))
    metrics_pyspark = pd.read_csv(DATA_DIR / "metrics_pyspark.csv")
    latest_forecast = pd.read_csv(DATA_DIR / "latest_forecast.csv")
    metrics_by_site = pd.read_csv(DATA_DIR / "metrics_by_site.csv")
    monthly_agg = pd.read_csv(DATA_DIR / "monthly_aggregate_test.csv")
    ts_sample = pd.read_csv(DATA_DIR / "test_timeseries_sample.csv")
    feature_sample = pd.read_csv(DATA_DIR / "feature_sample.csv")
    pyspark_code = (DATA_DIR / "run_et0_pyspark.py").read_text(encoding="utf-8")
    return {
        "pyspark_summary": pyspark_summary,
        "sklearn_summary": sklearn_summary,
        "experiment_meta": experiment_meta,
        "metrics_pyspark": metrics_pyspark,
        "latest_forecast": latest_forecast,
        "metrics_by_site": metrics_by_site,
        "monthly_agg": monthly_agg,
        "ts_sample": ts_sample,
        "feature_sample": feature_sample,
        "pyspark_code": pyspark_code,
    }


@st.cache_resource
def build_demo_predictor(feature_df: pd.DataFrame) -> Pipeline:
    """Fit a lightweight HistGBR on feature_sample.csv at startup (avoids cross-version pickle errors)."""
    clean_df = feature_df.dropna(subset=FEATURES + ["target_et0"])
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(max_leaf_nodes=15, random_state=42)),
        ]
    )
    pipe.fit(clean_df[FEATURES], clean_df["target_et0"])
    return pipe


def mean_monthly_ra(year: int, month: int, lat_deg: float) -> float:
    phi = math.radians(lat_deg)
    tan_phi, sin_phi, cos_phi = math.tan(phi), math.sin(phi), math.cos(phi)
    n_days = calendar.monthrange(year, month)[1]
    start_doy = (dt.date(year, month, 1) - dt.date(year, 1, 1)).days + 1
    ra_sum = 0.0
    for offset in range(n_days):
        angle = 2.0 * math.pi * (start_doy + offset) / 365.0
        dr = 1.0 + 0.033 * math.cos(angle)
        delta = 0.409 * math.sin(angle - 1.39)
        ws = math.acos(max(-1.0, min(1.0, -tan_phi * math.tan(delta))))
        ra_sum += (
            (24.0 * 60.0 / math.pi)
            * 0.0820
            * dr
            * (ws * sin_phi * math.sin(delta) + cos_phi * math.cos(delta) * math.sin(ws))
        )
    return ra_sum / n_days


def hargreaves_samani_et0(ra: float, tmmx: float, tmmn: float) -> float:
    tmean = 0.5 * (tmmx + tmmn)
    tr = max(0.0, tmmx - tmmn)
    return 0.0023 * 0.408 * ra * (tmean + 17.8) * math.sqrt(tr)


art = load_artifacts()
ps = art["pyspark_summary"]
sk = art["sklearn_summary"]

# Sidebar
with st.sidebar:
    st.markdown("### 🌾 Nile Delta ET0 Project")
    st.markdown(
        "**Big Data & Cloud ML Pipeline**\n\n"
        "- **Engine:** PySpark + Spark MLlib\n"
        "- **Cloud:** Databricks Serverless\n"
        "- **Storage:** Unity Catalog Delta Lake\n"
        "- **Job ID:** `83130446649973`\n"
        "- **Run ID:** `119291611967437`"
    )
    st.divider()
    st.markdown("**Unity Catalog Tables**")
    for tbl in ps["uc_tables"]:
        st.code(tbl, language=None)
    st.divider()
    st.caption("MSA University — CS455 Big Data & Analytics\n- Shehab Mazhar (192031)\n- Jana Mohamed Khaled (248965)\n- Omar Khaled (193687)")

# Hero Header
st.markdown(
    f"""
    <div class="hero-banner">
      <h1>Monthly ET0 Forecasting for Egypt's Nile Delta</h1>
      <p>End-to-End PySpark DataFrame ETL, Spark Window Feature Engineering &amp; Spark MLlib GBTRegressor on Databricks Serverless</p>
      <div class="badge-row">
        <span class="pill pill-ok">Databricks Job: SUCCEEDED ({ps['elapsed_seconds']}s)</span>
        <span class="pill">Raw Rows Scanned: {ps['source_rows_scanned']:,}</span>
        <span class="pill">Feature Rows: {ps['feature_rows_total']:,}</span>
        <span class="pill">PySpark MLlib Test MAE: {ps['test_metrics'][-1]['MAE']:.4f} mm/day</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top KPIs
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Raw CSV Rows Scanned", f"{ps['source_rows_scanned']:,}", "17 TerraClimate files")
c2.metric("Nile Delta Clean Rows", f"{sk['data_stats']['selected_clean_rows']:,}", "0 missing / 0 duplicates")
c3.metric("Engineered Features", f"{ps['feature_rows_total']:,}", f"{ps['min_feature_date']} → {ps['max_feature_date']}")
c4.metric("PySpark GBT Test MAE", f"{ps['test_metrics'][-1]['MAE']:.4f} mm/d", "-83.0% vs Persistence")
c5.metric("PySpark GBT Test RMSE", f"{ps['test_metrics'][-1]['RMSE']:.4f} mm/d", "maxDepth=5, maxIter=50")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📊 Benchmark & Pipeline",
        "🗺️ Nile Delta Spatial Map",
        "📈 Time-Series Explorer",
        "🧮 Live ET0 Predictor",
        "💻 PySpark Code & Exports",
    ]
)

with tab1:
    col_l, col_r = st.columns([1.2, 1.0])
    with col_l:
        st.subheader("Model Error Comparison (134,460 Unseen Test Rows)")
        mdf = art["metrics_pyspark"].copy()
        mdf_long = mdf.melt(id_vars="model", value_vars=["MAE", "RMSE"], var_name="Metric", value_name="Error (mm/day)")
        fig_m = px.bar(
            mdf_long,
            x="model",
            y="Error (mm/day)",
            color="Metric",
            barmode="group",
            text_auto=".4f",
            color_discrete_map={"MAE": "#0F2744", "RMSE": "#0D9488"},
        )
        fig_m.update_layout(xaxis_title="", legend_title="", margin=dict(t=20, b=20))
        st.plotly_chart(fig_m, use_container_width=True)

    with col_r:
        st.subheader("Verified Databricks Metrics Table")
        st.dataframe(
            mdf[["model", "MAE", "MSE", "RMSE"]].style.format({"MAE": "{:.4f}", "MSE": "{:.4f}", "RMSE": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )
        st.info(
            f"**Hyperparameter Tuning (Validation Split — {ps['validation_rows']:,} rows):**\n"
            f"- `maxDepth=3, maxIter=50`: MAE = `{ps['candidates'][0]['validation_MAE']:.4f}`\n"
            f"- `maxDepth=5, maxIter=50`: MAE = `{ps['candidates'][1]['validation_MAE']:.4f}` **(Selected)**\n\n"
            f"Single-node `HistGradientBoostingRegressor` benchmark on the same Databricks split achieved "
            f"`MAE = {sk['test_metrics'][-1]['MAE']:.4f}`."
        )

    st.divider()
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        st.subheader("PySpark ETL Filtering Funnel")
        funnel_df = pd.DataFrame(
            {
                "Stage": ["Raw CSVs Scanned", "Nile Delta Clean Rows", "Valid Feature Rows"],
                "Rows": [
                    ps["source_rows_scanned"],
                    sk["data_stats"]["selected_clean_rows"],
                    ps["feature_rows_total"],
                ],
            }
        )
        fig_f = px.bar(
            funnel_df,
            x="Rows",
            y="Stage",
            orientation="h",
            text="Rows",
            color="Stage",
            color_discrete_sequence=["#334155", "#0284C7", "#0D9488"],
        )
        fig_f.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_f.update_layout(showlegend=False, yaxis_title="", xaxis_range=[0, 25_000_000], margin=dict(t=10, b=10))
        st.plotly_chart(fig_f, use_container_width=True)

    with col_f2:
        st.subheader("Chronological Train / Validation / Test Split")
        split_df = pd.DataFrame(
            {
                "Split": ["Train (< 2005-03)", "Validation (2005-03 – 2015-01)", "Test (>= 2015-02)"],
                "Rows": [ps["train_rows"], ps["validation_rows"], ps["test_rows"]],
            }
        )
        fig_s = px.pie(
            split_df,
            names="Split",
            values="Rows",
            hole=0.48,
            color_discrete_sequence=["#0F2744", "#0284C7", "#0D9488"],
        )
        fig_s.update_traces(textinfo="percent+value")
        fig_s.update_layout(margin=dict(t=10, b=10))
        st.plotly_chart(fig_s, use_container_width=True)

with tab2:
    st.subheader("Nile Delta Spatial ET0 Forecast Map (2,241 Grid Points)")
    lf = art["latest_forecast"]
    view_choice = st.radio(
        "Color points by:",
        ["Forecast Next-Month ET0 (mm/day)", "Current Month ET0 (mm/day)", "Forecast Delta (Next - Current)"],
        horizontal=True,
    )
    lf_plot = lf.copy()
    lf_plot["delta_et0"] = lf_plot["forecast_et0_mm"] - lf_plot["et0_mm"]
    col_map = {
        "Forecast Next-Month ET0 (mm/day)": ("forecast_et0_mm", "Teal"),
        "Current Month ET0 (mm/day)": ("et0_mm", "Blues"),
        "Forecast Delta (Next - Current)": ("delta_et0", "RdBu_r"),
    }
    color_col, scale = col_map[view_choice]
    fig_map = px.scatter_mapbox(
        lf_plot,
        lat="latitude",
        lon="longitude",
        color=color_col,
        color_continuous_scale=scale,
        zoom=7.3,
        center={"lat": 30.88, "lon": 31.12},
        hover_data={
            "longitude": ":.4f",
            "latitude": ":.4f",
            "et0_mm": ":.3f",
            "forecast_et0_mm": ":.3f",
            "delta_et0": ":.3f",
        },
        height=520,
    )
    fig_map.update_layout(mapbox_style="open-street-map", margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig_map, use_container_width=True)

    st.subheader("Per-Site Error Distribution Across All 2,241 Nile Delta Sites")
    ms = art["metrics_by_site"]
    fig_box = px.box(
        ms,
        x="model",
        y="MAE",
        color="model",
        color_discrete_sequence=["#64748B", "#94A3B8", "#0284C7", "#0D9488"],
    )
    fig_box.update_layout(showlegend=False, xaxis_title="", yaxis_title="Site MAE (mm/day)", margin=dict(t=15, b=15))
    st.plotly_chart(fig_box, use_container_width=True)

with tab3:
    st.subheader("Aggregate Nile Delta Monthly Test Trajectory (Mean Over All Sites)")
    agg = art["monthly_agg"].sort_values("target_date")
    fig_agg = go.Figure()
    fig_agg.add_trace(go.Scatter(x=agg["target_date"], y=agg["target_et0"], name="Actual ET0", line=dict(color="#0F2744", width=2.6)))
    fig_agg.add_trace(go.Scatter(x=agg["target_date"], y=agg["Gradient boosting"], name="Gradient Boosting Forecast", line=dict(color="#0D9488", width=2.2, dash="dash")))
    fig_agg.add_trace(go.Scatter(x=agg["target_date"], y=agg["Persistence"], name="Persistence Baseline", line=dict(color="#94A3B8", width=1.4, dash="dot")))
    fig_agg.update_layout(yaxis_title="Mean Daily ET0 (mm/day)", xaxis_title="Target Month", hovermode="x unified", height=400)
    st.plotly_chart(fig_agg, use_container_width=True)

    st.subheader("Inspect Individual Nile Delta Grid Coordinates")
    ts = art["ts_sample"]
    ts["site_label"] = ts.apply(lambda r: f"Lon {r['longitude']:.4f}°E, Lat {r['latitude']:.4f}°N", axis=1)
    site_sel = st.selectbox("Select Grid Site:", sorted(ts["site_label"].unique()))
    site_df = ts[ts["site_label"] == site_sel].sort_values("target_date")
    fig_site = go.Figure()
    fig_site.add_trace(go.Scatter(x=site_df["target_date"], y=site_df["target_et0"], name="Actual ET0", mode="lines+markers", line=dict(color="#0F2744", width=2.2)))
    fig_site.add_trace(go.Scatter(x=site_df["target_date"], y=site_df["Gradient boosting"], name="Gradient Boosting", mode="lines+markers", line=dict(color="#0D9488", width=2.0, dash="dash")))
    fig_site.add_trace(go.Scatter(x=site_df["target_date"], y=site_df["Same month last year"], name="Same Month Last Year", line=dict(color="#0284C7", width=1.5, dash="dot")))
    fig_site.update_layout(yaxis_title="ET0 (mm/day)", xaxis_title="Target Month", hovermode="x unified", height=380)
    st.plotly_chart(fig_site, use_container_width=True)

with tab4:
    st.subheader("Interactive Hargreaves-Samani ET0 Calculator & Next-Month Predictor")
    st.caption(
        "Computes exact FAO-56 monthly Hargreaves-Samani ET0 from climate inputs and predicts next month's ET0 using a "
        "lightweight HistGradientBoostingRegressor fitted on `feature_sample.csv`."
    )
    demo_model = build_demo_predictor(art["feature_sample"])

    p1, p2, p3 = st.columns(3)
    with p1:
        lon = st.slider("Longitude (°E)", 29.75, 32.50, 31.10, step=0.05)
        lat = st.slider("Latitude (°N)", 30.00, 31.75, 30.85, step=0.05)
        month = st.selectbox("Current Observation Month (t)", list(range(1, 13)), index=4, format_func=lambda m: calendar.month_name[m])
        year = st.number_input("Year", min_value=1970, max_value=2030, value=2024, step=1)
    with p2:
        tmmx = st.slider("Mean Max Temp tmmx (°C)", 12.0, 42.0, 29.5, step=0.1)
        tmmn = st.slider("Mean Min Temp tmmn (°C)", 2.0, min(28.0, tmmx - 0.5), 17.5, step=0.1)
        pr = st.slider("Precipitation pr (mm)", 0.0, 80.0, 2.0, step=0.5)
        vpd = st.slider("Vapor Pressure Deficit vpd (kPa)", 0.2, 3.5, 1.35, step=0.05)
    with p3:
        ra = mean_monthly_ra(int(year), int(month), float(lat))
        et0_now = hargreaves_samani_et0(ra, float(tmmx), float(tmmn))
        et0_lag1 = st.number_input("Previous Month ET0 (et0_lag1)", 0.5, 9.0, round(max(0.5, et0_now - 0.6), 2), step=0.1)
        et0_mean3 = st.number_input("3-Month Mean ET0 (et0_mean3)", 0.5, 9.0, round(max(0.5, et0_now - 0.5), 2), step=0.1)
        et0_lag11 = st.number_input("Same Month Next Year Anchor (et0_lag11)", 0.5, 9.0, round(min(9.0, et0_now + 0.5), 2), step=0.1)

    target_month = (int(month) % 12) + 1
    sin_m = math.sin(2.0 * math.pi * target_month / 12.0)
    cos_m = math.cos(2.0 * math.pi * target_month / 12.0)

    X_input = pd.DataFrame(
        [[lon, lat, tmmx, tmmn, pr, vpd, et0_now, et0_lag1, et0_mean3, et0_lag11, sin_m, cos_m]],
        columns=FEATURES,
    )
    pred_next = float(demo_model.predict(X_input)[0])

    r1, r2, r3 = st.columns(3)
    r1.metric("Extraterrestrial Radiation (Ra)", f"{ra:.2f} MJ/m²/d")
    r2.metric(f"Current Month ET0 ({calendar.month_abbr[month]})", f"{et0_now:.3f} mm/day")
    r3.metric(f"Predicted Next-Month ET0 ({calendar.month_abbr[target_month]})", f"{pred_next:.3f} mm/day", f"{pred_next - et0_now:+.3f} vs current")

with tab5:
    st.subheader("Production PySpark + Spark MLlib Pipeline (`run_et0_pyspark.py`)")
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇️ Download run_et0_pyspark.py", art["pyspark_code"], file_name="run_et0_pyspark.py", mime="text/x-python")
    d2.download_button("⬇️ Download metrics_pyspark.csv", art["metrics_pyspark"].to_csv(index=False), file_name="metrics_pyspark.csv", mime="text/csv")
    d3.download_button("⬇️ Download summary_pyspark.json", json.dumps(ps, indent=2), file_name="summary_pyspark.json", mime="application/json")
    st.code(art["pyspark_code"], language="python")
