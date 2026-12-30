"""AtmoGuard-AI — Unified Atmospheric AQI & Industrial Equipment Fault Command Dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from atmoguard.atmosphere.cleaning import clean_air_quality_data
from atmoguard.atmosphere.dataset_builder import REGIONS, generate_raw_multiyear_dataset
from atmoguard.atmosphere.epa_aqi import aqi_to_category
from atmoguard.atmosphere.features import build_forecasting_frame
from atmoguard.atmosphere.forecasting import (
    load_forecast_bundle,
    predict_single_scenario,
    save_forecast_bundle,
    train_and_evaluate_forecasters,
)
from atmoguard.charts import (
    make_aqi_timeseries_fig,
    make_coupled_timeline_fig,
    make_forecast_comparison_fig,
    make_live_fft_fig,
    make_regional_map_fig,
    make_ventilation_physics_fig,
)
from atmoguard.coupling import (
    CoupledOperatingState,
    evaluate_coupled_daily_timeline,
    simulate_environmentally_coupled_motor,
)
from atmoguard.equipment.features import extract_features_batch
from atmoguard.equipment.monitor import MotoGuardMonitor
from atmoguard.equipment.physics_simulator import generate_labeled_dataset
from atmoguard.equipment.pipeline import (
    load_model_artifact,
    save_model_artifact,
    train_and_select_model,
)


st.set_page_config(
    page_title="AtmoGuard-AI | Coupled Air Quality & Equipment Fault Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Loading multi-year atmospheric dataset...")
def load_atmosphere_data():
    clean_path = ROOT / "data" / "processed" / "urban_air_quality_clean_2019_2024.csv"
    audit_path = ROOT / "data" / "processed" / "cleaning_audit_report.json"
    if clean_path.exists() and audit_path.exists():
        return pd.read_csv(clean_path, parse_dates=["date"]), json.loads(audit_path.read_text(encoding="utf-8"))
    raw_df = generate_raw_multiyear_dataset(seed=2024, inject_dirty_artifacts=True)
    clean_df, audit = clean_air_quality_data(raw_df)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(clean_path, index=False)
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return clean_df, audit


@st.cache_resource(show_spinner="Loading AQI forecasting & motor fault ML models...")
def load_models(clean_df: pd.DataFrame):
    atmo_path = ROOT / "models" / "aqi_forecasters.joblib"
    preds_path = ROOT / "results" / "test_predictions_2024.csv"
    eq_path = ROOT / "models" / "equipment_fault_model.joblib"

    if atmo_path.exists() and preds_path.exists():
        atmo_bundle = load_forecast_bundle(atmo_path)
        preds_df = pd.read_csv(preds_path, parse_dates=["date"])
    else:
        feat_df = build_forecasting_frame(clean_df)
        bench = train_and_evaluate_forecasters(feat_df, seed=42)
        save_forecast_bundle(bench, atmo_path)
        preds_path.parent.mkdir(parents=True, exist_ok=True)
        bench.test_predictions_df.to_csv(preds_path, index=False)
        atmo_bundle = load_forecast_bundle(atmo_path)
        preds_df = bench.test_predictions_df

    if eq_path.exists():
        eq_model = load_model_artifact(eq_path)
    else:
        wins = generate_labeled_dataset(samples_per_class=240, seed=42)
        eq_bench = train_and_select_model(extract_features_batch(wins, include_label=True), seed=42, cv_folds=3)
        save_model_artifact(eq_bench.best_pipeline, eq_path)
        eq_model = eq_bench.best_pipeline

    return atmo_bundle, preds_df, MotoGuardMonitor(eq_model)


def main() -> None:
    clean_df, audit = load_atmosphere_data()
    atmo_bundle, preds_df, monitor = load_models(clean_df)

    st.title("AtmoGuard-AI — Coupled Urban Air Quality & Equipment Fault Intelligence")
    st.caption(
        "Unifying multi-year (2019–2024) boundary-layer AQI forecasting with physics-informed "
        "air-handling motor fault classification and deterministic fail-safe shutdown interlocks."
    )

    with st.sidebar:
        st.header("Facility & Region Controls")
        all_regions = sorted(clean_df["region"].unique().tolist())
        selected_regions = st.multiselect("Monitoring Basins", options=all_regions, default=all_regions)
        if not selected_regions:
            selected_regions = all_regions
        rolling_window = st.slider("AQI Rolling Window (Days)", 7, 90, 30, 7)

    filtered = clean_df[clean_df["region"].isin(selected_regions)].copy()

    k1, k2, k3, k4 = st.columns(4)
    mean_aqi = float(filtered["aqi"].mean())
    k1.metric("Mean Ambient AQI", f"{mean_aqi:.1f}", aqi_to_category(mean_aqi))
    k2.metric("Unhealthy+ Days (>100)", f"{(filtered['aqi'] > 100).mean()*100:.1f}%")
    k3.metric("Best AQI Model (2024 R²)", f"{atmo_bundle['metrics_test'][atmo_bundle['best_model_name']]['r2']:.3f}")
    k4.metric("Clean Audit Records", f"{audit['clean_rows']:,}")

    tab_coupled, tab_live, tab_atmo, tab_forecast, tab_audit = st.tabs(
        [
            "Coupled Air → Motor Stress (2024)",
            "Live Coupled Fault & Fail-Safe Lab",
            "Atmospheric Trends & Physics",
            "AQI Forecasting Benchmark",
            "Data Quality Audit",
        ]
    )

    with tab_coupled:
        site = st.selectbox(
            "Select Industrial Air-Handling Facility Site",
            options=all_regions,
            index=all_regions.index("Phoenix Valley") if "Phoenix Valley" in all_regions else 0,
        )
        site_df = clean_df[clean_df["region"] == site]
        coupled_df = evaluate_coupled_daily_timeline(site_df, monitor=monitor, year=2024, seed=2025)
        st.plotly_chart(make_coupled_timeline_fig(coupled_df), use_container_width=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mean Motor Peak Temp", f"{coupled_df['motor_temp_max_c'].mean():.1f} °C")
        c2.metric("Early Fault Days (ML)", f"{int((coupled_df['safety_status'] == 'FAULT_DETECTED').sum())}")
        c3.metric("Safe Shutdown Alerts", f"{int((coupled_df['safety_status'] == 'SAFE_SHUTDOWN_ALERT').sum())}")
        c4.metric("r(AQI, Motor T_max)", f"{coupled_df['aqi'].corr(coupled_df['motor_temp_max_c']):.3f}")

    with tab_live:
        st.subheader("End-to-End Closed-Loop Simulator: Forecasted Air Quality → Blower Telemetry → Fail-Safe Interlock")
        s1, s2, s3 = st.columns(3)
        with s1:
            sim_region = st.selectbox("Facility Basin", options=list(REGIONS.keys()), key="live_reg")
            sim_month = st.slider("Month", 1, 12, 7)
            sim_temp = st.slider("Ambient Temperature (°C)", -10.0, 46.0, 36.0, 0.5)
            sim_wind = st.slider("Wind Speed u (m/s)", 0.5, 12.0, 1.8, 0.1)
            sim_pbl = st.slider("PBL Height h_PBL (m)", 160.0, 2000.0, 420.0, 20.0)
        with s2:
            sim_pm25 = st.slider("Intake PM2.5 (µg/m³)", 2.0, 180.0, 58.0, 1.0)
            sim_pm10 = st.slider("Intake PM10 (µg/m³)", 5.0, 300.0, 125.0, 2.0)
            sim_humidity = st.slider("Relative Humidity (%)", 10.0, 95.0, 45.0, 1.0)
            sim_precip = st.slider("Precipitation (mm)", 0.0, 30.0, 0.0, 0.5)
            sim_yest_aqi = st.slider("Yesterday's AQI", 15.0, 220.0, 115.0, 1.0)
        with s3:
            sim_rpm = st.slider("Blower Shaft Speed (RPM)", 1200.0, 3600.0, 2400.0, 100.0)
            sim_filter_age = st.slider("Intake Filter Age (Days)", 1.0, 180.0, 75.0, 5.0)
            sim_dropout = st.slider("Simulated Sensor Missingness (%)", 0, 40, 0, 5) / 100.0
            sim_spikes = st.slider("Simulated ADC Saturation Spikes", 0, 30, 0, 5)

        aqi_fc = predict_single_scenario(
            model=atmo_bundle["models"][atmo_bundle["best_model_name"]],
            region=sim_region,
            month=sim_month,
            is_weekend=False,
            temp_c=sim_temp,
            humidity_pct=sim_humidity,
            wind_speed_ms=sim_wind,
            precip_mm=sim_precip,
            pbl_height_m=sim_pbl,
            yesterday_aqi=sim_yest_aqi,
            rolling_7d_aqi=max(20.0, sim_yest_aqi * 0.9),
            yesterday_pm25=sim_pm25,
            yesterday_o3=55.0,
            interval_halfwidth_90=float(atmo_bundle["residual_interval_halfwidth_90"]),
        )

        state = CoupledOperatingState(
            ambient_temp_c=sim_temp,
            humidity_pct=sim_humidity,
            pm25_ugm3=sim_pm25,
            pm10_ugm3=sim_pm10,
            aqi=float(aqi_fc["predicted_aqi"]),
            base_rpm=sim_rpm,
            filter_age_days=sim_filter_age,
            sensor_dropout_fraction=sim_dropout,
            sensor_spike_count=int(sim_spikes),
        )
        win, assess = simulate_environmentally_coupled_motor(state, monitor=monitor, rng=np.random.default_rng(7))
        dec = assess.motor_decision

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Forecasted Next-Day AQI", f"{aqi_fc['predicted_aqi']}", str(aqi_fc["category"]))
        m2.metric("Fouled Thermal Resistance", f"{assess.effective_r_th_c_per_w:.3f} °C/W")
        m3.metric("Equipment Safety Status", dec.status.value)
        m4.metric("Composite Risk Score", f"{assess.composite_risk_score:.1f} / 100")

        st.info(
            f"**ML Diagnosis**: `{dec.predicted_fault}` (confidence: {dec.ml_confidence:.1%}) | "
            f"**Fallback Triggered**: `{dec.fallback_triggered}` {dec.triggered_rules} | "
            f"**Action**: {dec.recommended_action}"
        )
        st.plotly_chart(make_live_fft_fig(win.vibration_g, win.vib_fs_hz, win.rpm), use_container_width=True)

    with tab_atmo:
        st.plotly_chart(make_aqi_timeseries_fig(filtered, rolling_days=rolling_window), use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(make_regional_map_fig(filtered), use_container_width=True)
        with c2:
            st.plotly_chart(make_ventilation_physics_fig(filtered), use_container_width=True)

    with tab_forecast:
        st.subheader("Chronological AQI Regression Benchmark (Train: 2019–22 | Val: 2023 | Test: 2024)")
        st.dataframe(
            pd.DataFrame.from_dict(atmo_bundle["metrics_test"], orient="index").reset_index().rename(columns={"index": "Model"}),
            use_container_width=True,
            hide_index=True,
        )
        fc_reg = st.selectbox("Forecast Region", options=all_regions, key="fc_reg")
        fc_mod = st.selectbox("Regression Model", options=list(atmo_bundle["models"].keys()), key="fc_mod")
        st.plotly_chart(
            make_forecast_comparison_fig(
                preds_df,
                region=fc_reg,
                model_name=fc_mod,
                halfwidth_90=float(atmo_bundle["residual_interval_halfwidth_90"]),
            ),
            use_container_width=True,
        )

    with tab_audit:
        st.subheader("Raw-to-Clean Environmental Telemetry Audit")
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Raw Records", f"{audit['raw_rows']:,}")
        a2.metric("Clean Records", f"{audit['clean_rows']:,}")
        a3.metric("Duplicates Removed", f"{audit['duplicates_removed']:,}")
        a4.metric("Cells Imputed", f"{audit['cells_imputed_total']:,}")


if __name__ == "__main__":
    main()
