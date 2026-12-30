"""Unified interactive Plotly dashboard builders and static README figure exporters."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from atmoguard.equipment.fallback import SafetyStatus
from atmoguard.equipment.monitor import MotoGuardMonitor
from atmoguard.equipment.physics_simulator import apply_sensor_corruption, simulate_sensor_window


SEASON_ORDER = ["Winter", "Spring", "Summer", "Autumn"]
REGION_PALETTE = {
    "Los Angeles Basin": "#2563eb",
    "Salt Lake Valley": "#7c3aed",
    "Phoenix Valley": "#ea580c",
    "Houston Ship Channel": "#0891b2",
    "Denver Front Range": "#059669",
    "Chicago Metro": "#475569",
}


# ---------------------------------------------------------------------------
# Interactive Plotly Builders (used by app.py)
# ---------------------------------------------------------------------------


def make_aqi_timeseries_fig(df: pd.DataFrame, rolling_days: int = 30) -> go.Figure:
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=50, fillcolor="#16a34a", opacity=0.06, line_width=0)
    fig.add_hrect(y0=50, y1=100, fillcolor="#eab308", opacity=0.07, line_width=0)
    fig.add_hrect(y0=100, y1=150, fillcolor="#f97316", opacity=0.07, line_width=0)

    for region, grp in df.sort_values("date").groupby("region", sort=True):
        roll = grp["aqi"].rolling(window=rolling_days, min_periods=5).mean()
        fig.add_trace(
            go.Scatter(
                x=grp["date"],
                y=roll,
                mode="lines",
                name=f"{region} ({rolling_days}d avg)",
                line={"width": 2.1, "color": REGION_PALETTE.get(str(region), "#2563eb")},
            )
        )
    fig.update_layout(
        title=f"Multi-Year Urban AQI Trends ({rolling_days}-Day Rolling Mean)",
        xaxis_title="Date",
        yaxis_title="US EPA AQI",
        hovermode="x unified",
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        height=420,
    )
    return fig


def make_ventilation_physics_fig(df: pd.DataFrame) -> go.Figure:
    sample = df.sample(n=min(2400, len(df)), random_state=42)
    fig = px.scatter(
        sample,
        x="ventilation_index_m2s",
        y="pm25_ugm3",
        color="season",
        category_orders={"season": SEASON_ORDER},
        opacity=0.45,
        hover_data=["region", "wind_speed_ms", "pbl_height_m", "aqi"],
        title="Atmospheric Boundary-Layer Dispersion: PM2.5 vs. Ventilation Index (V = u · h_PBL)",
        labels={
            "ventilation_index_m2s": "Ventilation Coefficient V = u · h_PBL (m²/s)",
            "pm25_ugm3": "PM2.5 (µg/m³)",
            "season": "Season",
        },
        template="plotly_white",
        height=410,
    )
    fig.update_xaxes(range=[0, min(9500, float(sample["ventilation_index_m2s"].quantile(0.99)))])
    fig.update_yaxes(range=[0, min(120, float(sample["pm25_ugm3"].quantile(0.99)) + 10)])
    return fig


def make_regional_map_fig(df: pd.DataFrame) -> go.Figure:
    summary = (
        df.groupby(["region", "climate_regime", "latitude", "longitude"], as_index=False)
        .agg(
            mean_aqi=("aqi", "mean"),
            mean_pm25=("pm25_ugm3", "mean"),
            mean_o3=("o3_ppb", "mean"),
            unhealthy_days=("aqi", lambda s: int((s > 100).sum())),
        )
    )
    fig = px.scatter_geo(
        summary,
        lat="latitude",
        lon="longitude",
        size="mean_aqi",
        color="mean_aqi",
        hover_name="region",
        hover_data={
            "climate_regime": True,
            "mean_aqi": ":.1f",
            "mean_pm25": ":.1f",
            "mean_o3": ":.1f",
            "unhealthy_days": True,
            "latitude": False,
            "longitude": False,
        },
        scope="usa",
        color_continuous_scale="YlOrRd",
        size_max=34,
        title="Regional Urban Monitoring Network & Industrial Air-Handling Sites",
        template="plotly_white",
        height=410,
    )
    fig.update_geos(showland=True, landcolor="#f1f5f9", subunitcolor="#cbd5e1", lakecolor="#e0f2fe")
    fig.update_layout(margin={"l": 10, "r": 10, "t": 55, "b": 10})
    return fig


def make_forecast_comparison_fig(
    pred_df: pd.DataFrame,
    region: str,
    model_name: str,
    halfwidth_90: float,
) -> go.Figure:
    sub = pred_df[pred_df["region"] == region].sort_values("date")
    pred_col = f"pred_{model_name}" if f"pred_{model_name}" in sub.columns else "pred_best"
    y_hat = sub[pred_col].to_numpy(dtype=np.float64)
    upper = np.clip(y_hat + halfwidth_90, 0.0, 500.0)
    lower = np.clip(y_hat - halfwidth_90, 0.0, 500.0)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=pd.concat([sub["date"], sub["date"][::-1]]),
            y=np.concatenate([upper, lower[::-1]]),
            fill="toself",
            fillcolor="rgba(37, 99, 235, 0.14)",
            line={"color": "rgba(255,255,255,0)"},
            name="90% Empirical Prediction Band",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(x=sub["date"], y=sub["actual_aqi"], mode="lines", name="Observed AQI", line={"color": "#0f172a", "width": 1.5})
    )
    fig.add_trace(
        go.Scatter(x=sub["date"], y=y_hat, mode="lines", name=f"Forecast ({model_name})", line={"color": "#2563eb", "width": 2.0})
    )
    fig.update_layout(
        title=f"2024 Chronological AQI Forecast — {region} ({model_name})",
        xaxis_title="2024 Held-Out Test Year",
        yaxis_title="Daily US EPA AQI",
        hovermode="x unified",
        template="plotly_white",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0.0},
        height=410,
    )
    return fig


def make_coupled_timeline_fig(coupled_df: pd.DataFrame) -> go.Figure:
    """Dual-panel Plotly figure linking ambient AQI/PM2.5 directly to blower thermal stress & alerts."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        subplot_titles=(
            "Ambient Urban Air Quality (AQI & PM2.5 Particulate Intake)",
            "Coupled Air-Handling Motor Housing Temp (°C) & Fail-Safe Status",
        ),
    )
    fig.add_trace(
        go.Scatter(x=coupled_df["date"], y=coupled_df["aqi"], mode="lines", name="Ambient AQI", line={"color": "#ea580c", "width": 1.7}),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=coupled_df["date"], y=coupled_df["pm25_ugm3"], mode="lines", name="PM2.5 (µg/m³)", line={"color": "#7c3aed", "width": 1.4, "dash": "dot"}),
        row=1,
        col=1,
    )

    status_colors = {
        "NORMAL": "#16a34a",
        "WARNING": "#eab308",
        "FAULT_DETECTED": "#f97316",
        "SAFE_SHUTDOWN_ALERT": "#dc2626",
    }
    fig.add_trace(
        go.Scatter(
            x=coupled_df["date"],
            y=coupled_df["motor_temp_max_c"],
            mode="lines",
            name="Motor Peak Temp (°C)",
            line={"color": "#1d4ed8", "width": 1.6},
        ),
        row=2,
        col=1,
    )
    for st_name, col_hex in status_colors.items():
        mask = coupled_df["safety_status"] == st_name
        if mask.any():
            sub = coupled_df[mask]
            fig.add_trace(
                go.Scatter(
                    x=sub["date"],
                    y=sub["motor_temp_max_c"],
                    mode="markers",
                    name=st_name.replace("_", " ").title(),
                    marker={"color": col_hex, "size": 6.5 if st_name != "NORMAL" else 4.0},
                ),
                row=2,
                col=1,
            )

    fig.add_hline(y=95.0, line_dash="dash", line_color="#dc2626", row=2, col=1)
    fig.update_yaxes(title_text="AQI / PM2.5", row=1, col=1)
    fig.update_yaxes(title_text="Motor Temp (°C)", row=2, col=1)
    fig.update_layout(
        template="plotly_white",
        height=540,
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.04, "x": 0.0},
    )
    return fig


def make_live_fft_fig(vib_g: np.ndarray, fs_hz: float, rpm: float) -> go.Figure:
    """Interactive FFT spectrum of the coupled blower vibration window."""
    vib = np.asarray(vib_g, dtype=np.float64)
    vib = vib[np.isfinite(vib)]
    if len(vib) < 32:
        return go.Figure()
    vib = vib - np.mean(vib)
    hann = np.hanning(len(vib))
    spec = np.abs(np.fft.rfft(vib * hann)) / (0.5 * np.sum(hann))
    freqs = np.fft.rfftfreq(len(vib), d=1.0 / fs_hz)
    f_shaft = rpm / 60.0

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=freqs, y=spec, mode="lines", name="Vibration FFT", line={"color": "#2563eb", "width": 1.5}))
    for mult in (1, 2, 3):
        fig.add_vline(x=f_shaft * mult, line_dash="dash", line_color="#64748b", opacity=0.6, annotation_text=f"{mult}x")
    fig.update_layout(
        title=f"Coupled Blower Accelerometer FFT Spectrum (Shaft Speed f_r = {f_shaft:.1f} Hz)",
        xaxis_title="Frequency (Hz)",
        yaxis_title="Amplitude (g)",
        xaxis_range=[0, 720],
        template="plotly_white",
        height=340,
    )
    return fig


# ---------------------------------------------------------------------------
# Static Publication-Quality README Figure Exporters
# ---------------------------------------------------------------------------


def export_unified_readme_figures(
    clean_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    atmo_metrics_test: Dict[str, Dict[str, float]],
    best_atmo_model: str,
    coupled_df: pd.DataFrame,
    motor_stress: Dict[str, object],
    monitor: MotoGuardMonitor,
    assets_dir: str | Path,
) -> List[Path]:
    """Export 4 publication-grade figures showcasing both subsystems and their physical coupling."""
    out_dir = Path(assets_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
        }
    )
    saved: List[Path] = []

    # 1. Coupled Environmental-to-Motor Stress Figure (The Signature Bridge Plot!)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.6, 6.4), sharex=True, constrained_layout=True)
    ax1.plot(coupled_df["date"], coupled_df["aqi"], color="#ea580c", lw=1.4, label="Ambient Urban AQI")
    ax1.axhline(100, color="#dc2626", ls=":", lw=1.1, label="EPA Unhealthy-for-Sensitive Threshold (100)")
    ax1.set_ylabel("Ambient AQI")
    ax1.set_title(
        "AtmoGuard-AI Coupled Physics (2024 Phoenix Valley): Ambient Air Quality Driving Blower Thermal & Fault Stress",
        fontweight="bold",
    )
    ax1.grid(alpha=0.22)
    ax1.legend(loc="upper right", fontsize=8.8)

    ax2.plot(coupled_df["date"], coupled_df["motor_temp_max_c"], color="#1d4ed8", lw=1.35, alpha=0.85, label="Coupled Blower Peak Housing Temp (°C)")
    fault_mask = coupled_df["safety_status"] == "FAULT_DETECTED"
    shut_mask = coupled_df["safety_status"] == "SAFE_SHUTDOWN_ALERT"
    if fault_mask.any():
        ax2.scatter(
            coupled_df.loc[fault_mask, "date"],
            coupled_df.loc[fault_mask, "motor_temp_max_c"],
            color="#f97316",
            s=18,
            zorder=4,
            label="Early Fault Detected (ML)",
        )
    if shut_mask.any():
        ax2.scatter(
            coupled_df.loc[shut_mask, "date"],
            coupled_df.loc[shut_mask, "motor_temp_max_c"],
            color="#dc2626",
            marker="X",
            s=42,
            zorder=5,
            label="SAFE_SHUTDOWN_ALERT (Interlock)",
        )
    ax2.axhline(95.0, color="#dc2626", ls="--", lw=1.2, label="Critical Thermal Shutdown Limit (95 °C)")
    ax2.set_ylabel("Blower Housing Temp (°C)")
    ax2.set_xlabel("2024 Operational Timeline")
    ax2.grid(alpha=0.22)
    ax2.legend(loc="upper left", ncol=2, fontsize=8.5)
    p1 = out_dir / "coupled_env_motor_stress.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Atmospheric Boundary-Layer Physics & 2024 Chronological AQI Forecast
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), constrained_layout=True)
    slc = clean_df[clean_df["region"] == "Salt Lake Valley"]
    vent = slc["ventilation_index_m2s"].to_numpy()
    pm25 = slc["pm25_ugm3"].to_numpy()
    is_win = slc["season"] == "Winter"
    ax1.scatter(vent[~is_win], pm25[~is_win], s=10, alpha=0.35, color="#60a5fa", label="Non-Winter")
    ax1.scatter(vent[is_win], pm25[is_win], s=14, alpha=0.55, color="#dc2626", label="Winter Cold-Pool Inversions")
    bins = np.quantile(vent, np.linspace(0.02, 0.96, 16))
    bx, by = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (vent >= lo) & (vent < hi)
        if np.sum(m) >= 10:
            bx.append(float(np.median(vent[m])))
            by.append(float(np.median(pm25[m])))
    ax1.plot(bx, by, color="#0f172a", lw=2.2, label="Binned Median (C ∝ V⁻ᵞ)")
    ax1.set_xlim(0, float(np.percentile(vent, 98)))
    ax1.set_ylim(0, float(np.percentile(pm25, 99)) + 5)
    ax1.set_xlabel("Ventilation Coefficient V = u · h_PBL (m²/s)")
    ax1.set_ylabel("PM2.5 (µg/m³)")
    ax1.set_title("Boundary-Layer Box-Model Dispersion (Salt Lake Valley)", fontweight="bold")
    ax1.grid(alpha=0.22)
    ax1.legend(fontsize=8.5)

    model_names = list(atmo_metrics_test.keys())
    rmses = [atmo_metrics_test[m]["rmse"] for m in model_names]
    r2s = [atmo_metrics_test[m]["r2"] for m in model_names]
    pretty = {
        "Persistence_Baseline": "Persistence\nBaseline",
        "Ridge": "Ridge",
        "RandomForest": "Random\nForest",
        "GradientBoosting": "Gradient\nBoosting",
        "HistGradientBoosting": "HistGradient\nBoosting",
    }
    colors = ["#94a3b8" if "Persistence" in m else ("#2563eb" if m == best_atmo_model else "#60a5fa") for m in model_names]
    bars = ax2.bar([pretty.get(m, m) for m in model_names], rmses, color=colors, width=0.55)
    ax2.set_ylabel("Held-Out 2024 Test RMSE (AQI points)")
    ax2.set_title("Chronological AQI Forecasting Benchmark", fontweight="bold")
    ax2.grid(axis="y", alpha=0.22)
    for bar, rmse_val, r2_val in zip(bars, rmses, r2s):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            rmse_val + 0.35,
            f"{rmse_val:.2f}\n(R²={r2_val:.2f})",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )
    ax2.set_ylim(0, max(rmses) * 1.22)
    p2 = out_dir / "aqi_forecast_and_physics.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Equipment Fault Stress-Test Accuracy & SNR Robustness
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)
    snr_curve = motor_stress["snr_curve"]
    snrs = [pt["snr_db"] for pt in snr_curve]
    accs = [pt["accuracy"] * 100.0 for pt in snr_curve]
    f1s = [pt["f1_macro"] * 100.0 for pt in snr_curve]
    ax1.plot(snrs, accs, marker="o", lw=2.2, color="#2563eb", label="Accuracy (%)")
    ax1.plot(snrs, f1s, marker="s", lw=2.0, ls="--", color="#059669", label="Macro F1 (%)")
    ax1.axhline(92.0, color="#dc2626", ls=":", lw=1.4, label="92% Target Benchmark")
    ax1.invert_xaxis()
    ax1.set_ylim(30, 105)
    ax1.set_xlabel("Accelerometer Signal-to-Noise Ratio (dB)  [Noise Increases →]")
    ax1.set_ylabel("Classification Performance (%)")
    ax1.set_title("Equipment Fault ML Robustness vs. Sensor Noise", fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left")

    short_labels = {
        "early_incipient_faults": "Early\nIncipient",
        "noisy_low_snr": "Severe Noise\n(-2.5 to 3 dB)",
        "thermal_speed_shift": "Thermal &\nSpeed Shift",
        "partial_dropout_8pct": "8% Sensor\nDropout",
    }
    scen = motor_stress["scenarios"]
    names = [short_labels.get(k, k) for k in scen]
    vals = [v["accuracy"] * 100.0 for v in scen.values()]
    bars = ax2.bar(names, vals, color=["#2563eb", "#7c3aed", "#0891b2", "#059669"], width=0.56)
    ax2.axhline(92.0, color="#dc2626", ls=":", lw=1.4, label="92% Benchmark")
    ax2.set_ylim(65, 105)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title(
        f"Multi-Regime Stress Tests (Overall = {motor_stress['overall_stress_accuracy']:.2%})",
        fontweight="bold",
    )
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower right")
    for bar, val in zip(bars, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val + 0.7, f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.2)
    p3 = out_dir / "fault_stress_and_confusion.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. Deterministic Fail-Safe Shutdown Interlock Timeline
    rng = np.random.default_rng(314)
    stages = [
        ("Clean Air\nNormal Op", "normal", 0.0, None),
        ("Early\nUnbalance", "rotor_unbalance", 0.45, None),
        ("Dust-Induced\nBearing Wear", "bearing_wear", 0.55, None),
        ("Missing\nData (35%)", "bearing_wear", 0.55, "dropout"),
        ("ADC Sensor\nSpikes", "shaft_misalignment", 0.55, "spikes"),
        ("Heatwave +\nFouled Motor", "lubrication_degradation", 0.85, "overtemp"),
    ]
    x_steps = np.arange(len(stages))
    rms_vals, temp_vals, statuses, labels = [], [], [], []
    for lbl, fault, sev, corr in stages:
        win = simulate_sensor_window(fault, rng=rng, severity=sev, rpm=2100.0, load_factor=0.82, ambient_temp_c=26.0, snr_db=13.0)
        if corr == "dropout":
            win = apply_sensor_corruption(win, rng=rng, dropout_fraction=0.35)
        elif corr == "spikes":
            win = apply_sensor_corruption(win, rng=rng, spike_count=25)
        elif corr == "overtemp":
            win = apply_sensor_corruption(win, rng=rng, temp_offset_c=42.0)
        dec = monitor.diagnose(win)
        rms_vals.append(dec.sensor_health.vib_rms_g)
        temp_vals.append(dec.sensor_health.temp_max_c)
        statuses.append(dec.status)
        labels.append(lbl)

    st_colors = {
        SafetyStatus.NORMAL: "#16a34a",
        SafetyStatus.WARNING: "#eab308",
        SafetyStatus.FAULT_DETECTED: "#f97316",
        SafetyStatus.SAFE_SHUTDOWN_ALERT: "#dc2626",
    }
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.0), sharex=True, constrained_layout=True)
    for idx, st in enumerate(statuses):
        ax1.axvspan(idx - 0.42, idx + 0.42, color=st_colors[st], alpha=0.14)
        ax2.axvspan(idx - 0.42, idx + 0.42, color=st_colors[st], alpha=0.14)
    ax1.plot(x_steps, rms_vals, marker="o", color="#1d4ed8", lw=2.0, label="Vibration RMS (g)")
    ax1.axhline(6.5, color="#dc2626", ls="--", lw=1.2, label="Critical Vibration Limit (6.5 g)")
    ax1.set_ylim(0, 8.2)
    ax1.set_ylabel("Vibration RMS (g)")
    ax1.set_title("AtmoGuard-AI Fail-Safe Interlock Timeline: Early ML Classification & Safe-Shutdown Rules", fontweight="bold")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", ncol=2)
    for idx, st in enumerate(statuses):
        ax1.text(
            idx,
            5.75,
            st.value.replace("_", "\n"),
            ha="center",
            va="top",
            fontsize=7.8,
            fontweight="bold",
            color=st_colors[st],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": st_colors[st], "alpha": 0.94},
        )
    ax2.plot(x_steps, temp_vals, marker="s", color="#b91c1c", lw=2.0, label="Peak Housing Temp (°C)")
    ax2.axhline(95.0, color="#dc2626", ls="--", lw=1.2, label="Critical Temp Limit (95 °C)")
    ax2.set_ylabel("Temperature (°C)")
    ax2.set_xticks(x_steps)
    ax2.set_xticklabels(labels)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="upper left")
    p4 = out_dir / "failsafe_shutdown_timeline.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    return saved
