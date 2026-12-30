"""Physics-based coupling between ambient urban air quality and industrial blower health.

Models how ambient urban meteorology and particulate pollution (PM2.5, PM10, T_amb,
humidity, AQI) directly alter the operating physics of an industrial air-handling
exhaust-blower motor:
  1. Filter & cooling-fin particulate fouling raises effective thermal resistance:
       R_th_eff = R_th_0 * (1 + alpha_25 * (PM2.5 / 100) + alpha_10 * (PM10 / 250))
  2. Intake filter pressure drop raises mechanical shaft load factor L_eff.
  3. Ambient temperature T_amb directly shifts the lumped-capacitance motor
     thermal equilibrium: C_th * dT/dt = P_loss(L_eff, omega, mu) - (T - T_amb) / R_th_eff.
  4. Severe particulate / thermal episodes accelerate lubrication degradation and
     bearing wear severity, enabling proactive coupled AQI -> Equipment Risk forecasting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from atmoguard.atmosphere.epa_aqi import aqi_to_category, aqi_to_color
from atmoguard.equipment.fallback import SafetyStatus
from atmoguard.equipment.monitor import DiagnosticDecision, MotoGuardMonitor
from atmoguard.equipment.physics_simulator import (
    SensorWindow,
    SimulationConfig,
    apply_sensor_corruption,
    simulate_sensor_window,
)


@dataclass(frozen=True)
class CoupledOperatingState:
    """Ambient environmental conditions coupled to a rotating air-handling unit."""

    ambient_temp_c: float
    humidity_pct: float
    pm25_ugm3: float
    pm10_ugm3: float
    aqi: float
    base_rpm: float = 2100.0
    base_load: float = 0.72
    filter_age_days: float = 30.0
    sensor_dropout_fraction: float = 0.0
    sensor_spike_count: int = 0
    snr_db: float = 12.5


@dataclass
class CoupledRiskAssessment:
    """Unified output linking atmospheric pollution metrics to motor health & fail-safe state."""

    aqi: float
    aqi_category: str
    aqi_color: str
    effective_r_th_c_per_w: float
    effective_load_factor: float
    induced_fault_mode: str
    induced_severity: float
    motor_decision: DiagnosticDecision
    composite_risk_score: float


def compute_coupled_thermal_parameters(state: CoupledOperatingState) -> Dict[str, float | str]:
    """Derive fouled thermal resistance, effective shaft load, and stress-induced fault mode."""
    base_cfg = SimulationConfig()
    age_factor = 1.0 + 0.0025 * max(state.filter_age_days, 0.0)
    fouling = (
        0.24 * (max(state.pm25_ugm3, 0.0) / 100.0)
        + 0.14 * (max(state.pm10_ugm3, 0.0) / 250.0)
    ) * age_factor

    r_th_eff = float(base_cfg.thermal_resistance_c_per_w * (1.0 + np.clip(fouling, 0.0, 0.95)))
    load_eff = float(np.clip(state.base_load + 0.22 * fouling, 0.45, 1.18))

    # Determine environmentally driven degradation mechanism & incipient severity
    pm_stress = max(state.pm25_ugm3 - 22.0, 0.0) / 85.0 + max(state.pm10_ugm3 - 65.0, 0.0) / 220.0
    thermal_stress = max(state.ambient_temp_c - 28.0, 0.0) / 18.0
    humidity_stress = max(state.humidity_pct - 75.0, 0.0) / 45.0

    combined_stress = 0.55 * pm_stress + 0.35 * thermal_stress + 0.10 * humidity_stress

    if combined_stress < 0.18:
        fault_mode = "normal"
        severity = 0.0
    elif thermal_stress >= pm_stress and combined_stress >= 0.32:
        fault_mode = "lubrication_degradation"
        severity = float(np.clip(0.20 + 0.72 * combined_stress, 0.20, 0.95))
    else:
        fault_mode = "bearing_wear"
        severity = float(np.clip(0.18 + 0.68 * combined_stress, 0.18, 0.92))

    return {
        "effective_r_th_c_per_w": round(r_th_eff, 5),
        "effective_load_factor": round(load_eff, 4),
        "induced_fault_mode": fault_mode,
        "induced_severity": round(severity, 4),
        "fouling_fraction": round(float(fouling), 4),
    }


def simulate_environmentally_coupled_motor(
    state: CoupledOperatingState,
    monitor: MotoGuardMonitor,
    rng: Optional[np.random.Generator] = None,
) -> tuple[SensorWindow, CoupledRiskAssessment]:
    """Simulate blower telemetry under ambient air quality conditions and run MotoGuard diagnosis."""
    gen = rng if rng is not None else np.random.default_rng(42)
    params = compute_coupled_thermal_parameters(state)

    coupled_cfg = SimulationConfig(
        thermal_resistance_c_per_w=float(params["effective_r_th_c_per_w"]),
    )
    win = simulate_sensor_window(
        fault_type=str(params["induced_fault_mode"]),
        rng=gen,
        severity=float(params["induced_severity"]),
        rpm=state.base_rpm,
        load_factor=float(params["effective_load_factor"]),
        ambient_temp_c=state.ambient_temp_c,
        snr_db=state.snr_db,
        config=coupled_cfg,
    )

    if state.sensor_dropout_fraction > 0.0 or state.sensor_spike_count > 0:
        win = apply_sensor_corruption(
            win,
            rng=gen,
            dropout_fraction=state.sensor_dropout_fraction,
            spike_count=state.sensor_spike_count,
        )

    decision = monitor.diagnose(win)

    # Composite operational risk score [0..100] combining AQI hazard, housing temperature, & fail-safe state
    aqi_norm = np.clip(state.aqi / 200.0, 0.0, 1.0)
    temp_val = decision.sensor_health.temp_max_c
    temp_norm = np.clip((temp_val - 45.0) / 55.0, 0.0, 1.0) if np.isfinite(temp_val) else 1.0
    status_boost = {
        SafetyStatus.NORMAL: 0.0,
        SafetyStatus.WARNING: 0.25,
        SafetyStatus.FAULT_DETECTED: 0.45,
        SafetyStatus.SAFE_SHUTDOWN_ALERT: 0.80,
    }[decision.status]
    risk_score = float(np.clip(100.0 * (0.35 * aqi_norm + 0.35 * temp_norm + 0.30 * status_boost), 0.0, 100.0))

    assessment = CoupledRiskAssessment(
        aqi=round(float(state.aqi), 1),
        aqi_category=aqi_to_category(state.aqi),
        aqi_color=aqi_to_color(state.aqi),
        effective_r_th_c_per_w=float(params["effective_r_th_c_per_w"]),
        effective_load_factor=float(params["effective_load_factor"]),
        induced_fault_mode=str(params["induced_fault_mode"]),
        induced_severity=float(params["induced_severity"]),
        motor_decision=decision,
        composite_risk_score=round(risk_score, 1),
    )
    return win, assessment


def evaluate_coupled_daily_timeline(
    clean_region_df: pd.DataFrame,
    monitor: MotoGuardMonitor,
    year: int = 2024,
    seed: int = 2025,
) -> pd.DataFrame:
    """Evaluate coupled daily blower thermal load, ML fault status, and shutdown alerts over a year."""
    rng = np.random.default_rng(seed)
    sub = clean_region_df.copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub[sub["date"].dt.year == year].sort_values("date").reset_index(drop=True)

    rows: List[Dict[str, object]] = []
    # Filter ages continuously over 90-day maintenance cycles
    for idx, rec in sub.iterrows():
        filter_age = float((idx % 90) + 1)
        state = CoupledOperatingState(
            ambient_temp_c=float(rec["temp_c"]),
            humidity_pct=float(rec["humidity_pct"]),
            pm25_ugm3=float(rec["pm25_ugm3"]),
            pm10_ugm3=float(rec["pm10_ugm3"]),
            aqi=float(rec["aqi"]),
            filter_age_days=filter_age,
            snr_db=float(rng.uniform(10.0, 15.0)),
        )
        _, assess = simulate_environmentally_coupled_motor(state, monitor=monitor, rng=rng)
        rows.append(
            {
                "date": rec["date"],
                "region": rec["region"],
                "aqi": float(rec["aqi"]),
                "pm25_ugm3": float(rec["pm25_ugm3"]),
                "ambient_temp_c": float(rec["temp_c"]),
                "ventilation_index_m2s": float(rec["ventilation_index_m2s"]),
                "filter_age_days": filter_age,
                "effective_r_th": assess.effective_r_th_c_per_w,
                "motor_temp_max_c": round(float(assess.motor_decision.sensor_health.temp_max_c), 2),
                "motor_vib_rms_g": round(float(assess.motor_decision.sensor_health.vib_rms_g), 3),
                "predicted_fault": assess.motor_decision.predicted_fault,
                "safety_status": assess.motor_decision.status.value,
                "fallback_triggered": bool(assess.motor_decision.fallback_triggered),
                "composite_risk_score": assess.composite_risk_score,
            }
        )

    return pd.DataFrame(rows)
