"""AgentWeather — Responsive Multi-Agent Weather & Air-Quality Dashboard."""

import json
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.agents.langgraph_ensemble import AgentWeatherGraph
from src.agents.logging_engine import LedgerManager
from src.config import DEFAULT_CITY, HAZARD_THRESHOLDS, METRIC_UNITS, MODELS_DIR, TARGET_METRICS
from src.explainability.shap_explainer import ModelExplainer
from src.hopsworks_client import FeatureStoreManager

st.set_page_config(
    page_title="AgentWeather | AI Meteorological Intelligence",
    page_icon="⛅",
    layout="wide",
    initial_sidebar_state="auto",
)

st.markdown("""
<style>
    .block-container { padding: 1.25rem 1.5rem 2rem; max-width: 1440px; }
    .hero-box {
        background: linear-gradient(135deg, rgba(14,165,233,0.16), rgba(99,102,241,0.14));
        border: 1px solid rgba(56,189,248,0.28);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 16px;
    }
    .hero-title { font-size: clamp(1.3rem, 2.4vw, 2rem); font-weight: 700; color: #F8FAFC; margin: 0; }
    .hero-sub { font-size: 0.92rem; color: #94A3B8; margin-top: 6px; line-height: 1.4; }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
        gap: 12px;
        margin-bottom: 12px;
    }
    .kpi-card {
        background: rgba(17,24,39,0.85);
        border: 1px solid rgba(148,163,184,0.16);
        border-radius: 12px;
        padding: 14px 16px;
    }
    .kpi-label { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.06em; color: #94A3B8; }
    .kpi-val { font-size: clamp(1.2rem, 1.8vw, 1.55rem); font-weight: 700; color: #F8FAFC; margin: 4px 0 2px; }
    .kpi-delta { font-size: 0.8rem; color: #38BDF8; }
    .alert-card { border-radius: 10px; padding: 14px 16px; margin-bottom: 10px; border-left: 4px solid; }
    .alert-CRITICAL { background: rgba(239,68,68,0.12); border-color: #EF4444; color: #FECACA; }
    .alert-WARNING  { background: rgba(245,158,11,0.12); border-color: #F59E0B; color: #FDE68A; }
    .alert-ADVISORY { background: rgba(99,102,241,0.14); border-color: #818CF8; color: #E0E7FF; }
    .alert-CLEAR    { background: rgba(16,185,129,0.12); border-color: #10B981; color: #A7F3D0; }
    .news-card {
        background: rgba(17,24,39,0.9);
        border: 1px solid rgba(56,189,248,0.22);
        border-radius: 12px;
        padding: 18px 22px;
        line-height: 1.65;
    }
    [data-baseweb="tab-list"] { overflow-x: auto; flex-wrap: nowrap; scrollbar-width: thin; }
    @media (max-width: 768px) {
        .block-container { padding: 0.75rem 0.75rem 1.5rem; }
        .hero-box, .news-card { padding: 14px 16px; }
        .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
        [data-testid="stHorizontalBlock"] { flex-direction: column !important; gap: 0.75rem; }
        [data-testid="column"] { width: 100% !important; flex: 1 1 100% !important; }
    }
    @media (max-width: 460px) {
        .kpi-grid { grid-template-columns: 1fr; }
    }
</style>
""", unsafe_allow_html=True)

METRIC_LABELS = {
    "aqi": "Air Quality (AQI)",
    "temperature_c": "Temperature (°C)",
    "precipitation_mm": "Precipitation (mm)",
    "rain_probability_pct": "Rain Probability (%)",
    "humidity_pct": "Humidity (%)",
    "uv_index": "UV Index",
    "wind_speed_kmh": "Wind Speed (km/h)",
    "wind_direction_deg": "Wind Direction (°)",
}

PLOT_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(17,24,39,0.55)",
    margin=dict(l=16, r=16, t=42, b=20),
    font=dict(color="#E2E8F0"),
)

THRESHOLD_LINES = {
    "aqi": (HAZARD_THRESHOLDS["aqi"]["sensitive"], "#F59E0B", "Sensitive (100)"),
    "temperature_c": (HAZARD_THRESHOLDS["temperature_c"]["heat_general"], "#EF4444", "Heat Advisory (36°C)"),
    "uv_index": (HAZARD_THRESHOLDS["uv_index"]["very_high_outdoor"], "#F59E0B", "Very High UV (8)"),
}

ledger = LedgerManager()
fs_manager = FeatureStoreManager()


def _aqi_badge(val: float) -> str:
    for limit, label in [(50, "Good"), (100, "Moderate"), (150, "Sensitive"), (200, "Unhealthy")]:
        if val <= limit:
            return label
    return "Hazardous"


def _plot(fig: go.Figure, height: int = 340, **extra):
    fig.update_layout(**PLOT_LAYOUT, height=height, **extra)
    st.plotly_chart(fig, use_container_width=True)


def _sync_city(target_city: str, fast_train: bool = True):
    from run_feature_pipeline import run_hourly_ingestion
    from run_training_pipeline import run_training_pipeline

    df_fs = run_hourly_ingestion(days_backfill=10 if fast_train else 40, city=target_city)
    run_training_pipeline(city=target_city, fast_mode=fast_train)
    latest = df_fs.iloc[-1].to_dict()
    feats = {m: float(latest.get(m, 20.0)) for m in TARGET_METRICS}
    AgentWeatherGraph().run(city=target_city, current_features=feats)


# --- Sidebar Controls ---
with st.sidebar:
    st.markdown("## ⛅ AgentWeather")
    st.caption("Serverless Multi-Agent Forecasting")
    city = st.text_input("Target City", value=DEFAULT_CITY).strip() or DEFAULT_CITY

    if ledger.get_latest_state().get("city", "").lower() != city.lower():
        with st.spinner(f"Loading forecast for {city}..."):
            _sync_city(city, fast_train=True)
        st.rerun()

    if st.button("⚡ Run Agent Workflow", type="primary", use_container_width=True):
        with st.spinner(f"Running agents for {city}..."):
            _sync_city(city, fast_train=True)
        st.rerun()

    if st.button("🔄 Retrain Models Now", use_container_width=True):
        with st.spinner("Training SARIMAX, RF, Ridge & PyTorch LSTM..."):
            from run_training_pipeline import run_training_pipeline
            run_training_pipeline(city=city)
        st.success("Training & Model Registry updated!")
        st.rerun()

# --- Load Data ---
forecast_df = ledger.get_forecast_ledger()
latest_state = ledger.get_latest_state()
agent_calls = ledger.get_agent_calls(limit=100)
agent_failures = ledger.get_agent_failures()
drift_df = ledger.get_drift_events()
feat_df = fs_manager.get_feature_group("weather_airquality_features", version=1)

last_run = latest_state.get("timestamp", "Pending")[:19].replace("T", " ") if latest_state else "Pending"
retrain_flag = latest_state.get("retrain_triggered", False)

st.markdown(
    f"<div class='hero-box'>"
    f"<div class='hero-title'>⛅ AgentWeather — 24h Predictive Intelligence</div>"
    f"<div class='hero-sub'>City: <b>{city}</b> &nbsp;|&nbsp; Last Run: <b>{last_run} UTC</b> "
    f"&nbsp;|&nbsp; Drift Auto-Retrain: <b>{'TRIGGERED' if retrain_flag else 'NOMINAL'}</b></div>"
    f"</div>",
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 24h Forecast",
    "📰 Report & Alerts",
    "🔬 EDA, Models & SHAP",
    "🛡️ Drift & Ledgers",
])

# ==================== TAB 1: 24H FORECAST ====================
with tab1:
    if not forecast_df.empty:
        run_df = forecast_df[forecast_df["timestamp"] == forecast_df["timestamp"].max()].copy()
        run_df["forecast_for_time"] = pd.to_datetime(run_df["forecast_for_time"], format="ISO8601")

        cards_html = []
        for m_key in TARGET_METRICS:
            sub = run_df[run_df["metric"] == m_key]["predicted_value"]
            mean_v = sub.mean() if not sub.empty else 0.0
            max_v = sub.max() if not sub.empty else 0.0
            min_v = sub.min() if not sub.empty else 0.0
            unit = METRIC_UNITS[m_key]
            if m_key == "aqi":
                delta = f"{_aqi_badge(max_v)} • Peak {max_v:.1f}"
            elif m_key in ("rain_probability_pct", "humidity_pct", "wind_speed_kmh", "wind_direction_deg"):
                delta = f"Range: {min_v:.0f}–{max_v:.0f} {unit}"
            else:
                delta = f"Peak: {max_v:.1f} {unit}"
            cards_html.append(
                f"<div class='kpi-card'><div class='kpi-label'>{METRIC_LABELS[m_key]}</div>"
                f"<div class='kpi-val'>{mean_v:.1f} {unit}</div>"
                f"<div class='kpi-delta'>{delta}</div></div>"
            )
        st.markdown(f"<div class='kpi-grid'>{''.join(cards_html)}</div>", unsafe_allow_html=True)

        c_left, c_right = st.columns([2.2, 1])
        with c_left:
            selected_m = st.selectbox("Inspect 24-Hour Trajectory", TARGET_METRICS, index=1, format_func=lambda m: METRIC_LABELS[m])
            m_df = run_df[run_df["metric"] == selected_m].sort_values("forecast_for_time")
            fig = px.area(
                m_df, x="forecast_for_time", y="predicted_value",
                title=f"24-Hour Forecast: {METRIC_LABELS[selected_m]}",
                labels={"forecast_for_time": "Time (UTC)", "predicted_value": METRIC_UNITS[selected_m]},
                color_discrete_sequence=["#38BDF8"],
            )
            fig.update_traces(mode="lines+markers", line=dict(width=3))
            if selected_m in THRESHOLD_LINES:
                y_val, color, label = THRESHOLD_LINES[selected_m]
                fig.add_hline(y=y_val, line_dash="dot", line_color=color, annotation_text=label)
            _plot(fig, height=370)

        with c_right:
            wind_spd = run_df[run_df["metric"] == "wind_speed_kmh"].sort_values("forecast_for_time")
            wind_dir = run_df[run_df["metric"] == "wind_direction_deg"].sort_values("forecast_for_time")
            if not wind_spd.empty and not wind_dir.empty:
                fig_wind = go.Figure(go.Scatterpolar(
                    r=wind_spd["predicted_value"].values,
                    theta=wind_dir["predicted_value"].values,
                    mode="markers",
                    marker=dict(size=9, color=wind_spd["predicted_value"].values, colorscale="Teal", showscale=True),
                ))
                _plot(fig_wind, height=370, title="24h Wind Compass (km/h & °)",
                      polar=dict(bgcolor="rgba(17,24,39,0.55)", angularaxis=dict(direction="clockwise", rotation=90)))
    else:
        st.info("No forecasts logged yet. Click **Run Agent Workflow** in the sidebar.")

# ==================== TAB 2: WEATHER REPORT & ALERTS ====================
with tab2:
    c_alerts, c_report = st.columns([1, 1.35])
    with c_alerts:
        st.subheader("🚨 Active Hazard Alerts")
        alerts = latest_state.get("alerts", [])
        if alerts:
            for a in alerts:
                sev = a.get("severity", "ADVISORY")
                st.markdown(
                    f"<div class='alert-card alert-{sev}'><b>[{sev}] {a.get('headline', '')}</b><br>"
                    f"<small>Audience: <b>{a.get('audience', '')}</b> • Metric: <code>{a.get('metric', '')}</code></small><br>"
                    f"{a.get('advice', '')}</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                "<div class='alert-card alert-CLEAR'><b>[ALL CLEAR] Nominal Conditions</b><br>"
                "No hazardous AQI, heat, UV, wind, or flood thresholds projected in the next 24 hours.</div>",
                unsafe_allow_html=True,
            )

    with c_report:
        st.subheader("🎙️ AI Broadcast Weather Report")
        report_md = latest_state.get("weather_report", "")
        if report_md:
            st.markdown(f"<div class='news-card'>\n\n{report_md}\n\n</div>", unsafe_allow_html=True)
        else:
            st.info("Run the Agent Workflow to generate the latest news-style weather bulletin.")

# ==================== TAB 3: EDA, MODELS & SHAP ====================
with tab3:
    st.subheader("📊 Exploratory Data Analysis (EDA)")
    if not feat_df.empty:
        eda_col1, eda_col2 = st.columns(2)
        with eda_col1:
            eda_m = st.selectbox("EDA Metric Distribution", TARGET_METRICS, key="eda_m", format_func=lambda m: METRIC_LABELS[m])
            _plot(px.histogram(feat_df, x=eda_m, nbins=30, marginal="box", title=f"Distribution: {METRIC_LABELS[eda_m]}", color_discrete_sequence=["#6366F1"]))
        with eda_col2:
            _plot(px.imshow(feat_df[TARGET_METRICS].corr().round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Cross-Metric Correlation Matrix"))
    else:
        st.info("Feature Store is empty. Run `python run_feature_pipeline.py` to populate EDA.")

    st.markdown("---")
    st.subheader("🏆 Model Registry & Validation Leaderboard")
    summary_path = os.path.join(MODELS_DIR, "model_evaluation_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            eval_summary = json.load(f)

        rows = [{
            "Metric": METRIC_LABELS.get(m, m),
            "Best Model": d["best_model"],
            "Best RMSE": d["best_rmse"],
            "Best MAE": d["models"].get(d["best_model"], {}).get("metrics", {}).get("mae", "-"),
            "Best R²": d["models"].get(d["best_model"], {}).get("metrics", {}).get("r2", "-"),
            "24h Naive RMSE": d["baseline_rmse"],
            "Gain vs Naive": f"+{d['improvement_pct']}%",
        } for m, d in eval_summary.items()]
        chart_rows = [
            {"Metric": m, "Model": name, "RMSE": info["metrics"]["rmse"]}
            for m, d in eval_summary.items()
            for name, info in d["models"].items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        _plot(px.bar(pd.DataFrame(chart_rows), x="Metric", y="RMSE", color="Model", barmode="group", title="Validation RMSE Comparison Across Model Families"), height=350)

        st.markdown("---")
        st.subheader("🔬 SHAP / Feature Explainability")
        shap_m = st.selectbox("Select Metric for Attribution", TARGET_METRICS, key="shap_m", format_func=lambda m: METRIC_LABELS[m])
        if not feat_df.empty:
            @st.cache_data(ttl=300, show_spinner="Computing SHAP attributions...")
            def _get_shap_explanation(metric_name: str, city_name: str, row_count: int):
                return ModelExplainer(metric_name).explain_features(feat_df.tail(10))

            exp_data = _get_shap_explanation(shap_m, city, len(feat_df))
            if "global_feature_importance" in exp_data:
                s_col1, s_col2 = st.columns(2)
                with s_col1:
                    imp_df = pd.DataFrame(list(exp_data["global_feature_importance"].items()), columns=["Feature", "Importance (%)"]).sort_values("Importance (%)", ascending=True)
                    _plot(px.bar(imp_df, x="Importance (%)", y="Feature", orientation="h", title=f"Global Attribution ({exp_data.get('method', 'SHAP')})", color_discrete_sequence=["#38BDF8"]))
                with s_col2:
                    local = exp_data.get("local_explanation_sample", {})
                    if local:
                        loc_df = pd.DataFrame([{"Feature": k, "Signed Impact": v["signed_impact"], "Value": v["feature_value"]} for k, v in local.items()])
                        colors = np.where(loc_df["Signed Impact"] >= 0, "#10B981", "#EF4444")
                        _plot(go.Figure(go.Bar(x=loc_df["Signed Impact"], y=loc_df["Feature"], orientation="h", marker_color=colors, text=loc_df["Value"])), title="Latest Observation Local Impact")
    else:
        st.info("No trained models found yet. Click **Retrain Models Now** in the sidebar.")

# ==================== TAB 4: DRIFT & AGENT LEDGERS ====================
with tab4:
    st.subheader("🛡️ Data & Model Drift Radar")
    if not drift_df.empty:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Drift Checks", len(drift_df))
        c2.metric("Drift Trigger Rate", f"{(drift_df['drift_detected'].sum() / len(drift_df)) * 100:.1f}%")
        c3.metric("Auto-Retrain Guard", "TRIGGERED" if retrain_flag else "ARMED")

        latest_drift = drift_df.tail(12).copy()
        latest_drift["label"] = latest_drift["metric"] + " (" + latest_drift["drift_type"] + ")"
        _plot(px.bar(latest_drift, x="label", y="score", color="drift_detected", color_discrete_map={True: "#EF4444", False: "#10B981"}, title="Recent Drift Scores vs Threshold"), height=320)
        st.dataframe(drift_df.tail(50), use_container_width=True, hide_index=True)
    else:
        st.info("No drift events logged yet.")

    st.markdown("---")
    st.subheader("🤖 LangGraph Execution & Audit Ledgers")
    l_tab1, l_tab2, l_tab3 = st.tabs(["📝 Forecast Ledger", "📞 LLM Call Log", "⚠️ Failure Log"])
    with l_tab1:
        st.dataframe(forecast_df.tail(100), use_container_width=True, hide_index=True) if not forecast_df.empty else st.write("Empty.")
    with l_tab2:
        if agent_calls:
            st.dataframe(pd.DataFrame(agent_calls)[["timestamp", "agent_name", "model", "latency_ms", "status", "prompt_snippet"]], use_container_width=True, hide_index=True)
        else:
            st.write("No LLM calls logged yet.")
    with l_tab3:
        if agent_failures:
            st.dataframe(pd.DataFrame(agent_failures), use_container_width=True, hide_index=True)
        else:
            st.success("Zero unhandled agent failures. Deterministic fallbacks maintained 100% availability.")

st.caption("AgentWeather • Serverless ML Pipeline • Hopsworks Feature Store • LangGraph Multi-Agent System")
