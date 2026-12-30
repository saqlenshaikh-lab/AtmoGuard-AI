"""Tests verifying physical coupling from ambient air quality to blower thermal & fault risk."""

from __future__ import annotations

import numpy as np

from atmoguard.coupling import (
    CoupledOperatingState,
    compute_coupled_thermal_parameters,
    simulate_environmentally_coupled_motor,
)
from atmoguard.equipment.fallback import SafetyStatus
from atmoguard.equipment.features import extract_features_batch
from atmoguard.equipment.monitor import MotoGuardMonitor
from atmoguard.equipment.physics_simulator import generate_labeled_dataset
from atmoguard.equipment.pipeline import train_and_select_model


def test_high_particulate_and_heat_increase_thermal_resistance_and_motor_stress() -> None:
    clean_air = CoupledOperatingState(
        ambient_temp_c=18.0, humidity_pct=45.0, pm25_ugm3=6.0, pm10_ugm3=14.0, aqi=32.0, filter_age_days=10.0
    )
    polluted_hot = CoupledOperatingState(
        ambient_temp_c=42.0, humidity_pct=70.0, pm25_ugm3=110.0, pm10_ugm3=240.0, aqi=185.0, filter_age_days=120.0
    )

    p_clean = compute_coupled_thermal_parameters(clean_air)
    p_hot = compute_coupled_thermal_parameters(polluted_hot)
    assert p_hot["effective_r_th_c_per_w"] > p_clean["effective_r_th_c_per_w"]
    assert p_hot["effective_load_factor"] > p_clean["effective_load_factor"]
    assert p_clean["induced_fault_mode"] == "normal"
    assert p_hot["induced_fault_mode"] != "normal"

    wins = generate_labeled_dataset(samples_per_class=70, seed=10)
    bench = train_and_select_model(extract_features_batch(wins, include_label=True), seed=10, cv_folds=3)
    monitor = MotoGuardMonitor(bench.best_pipeline)

    _, assess_clean = simulate_environmentally_coupled_motor(clean_air, monitor, rng=np.random.default_rng(1))
    _, assess_hot = simulate_environmentally_coupled_motor(polluted_hot, monitor, rng=np.random.default_rng(1))

    assert assess_hot.motor_decision.sensor_health.temp_max_c > assess_clean.motor_decision.sensor_health.temp_max_c + 20.0
    assert assess_hot.composite_risk_score > assess_clean.composite_risk_score

    # Verify sensor dropout on coupled motor still deterministically trips SAFE_SHUTDOWN_ALERT
    corrupted_state = CoupledOperatingState(
        ambient_temp_c=24.0, humidity_pct=50.0, pm25_ugm3=18.0, pm10_ugm3=35.0, aqi=60.0, sensor_dropout_fraction=0.30
    )
    _, assess_corr = simulate_environmentally_coupled_motor(corrupted_state, monitor, rng=np.random.default_rng(2))
    assert assess_corr.motor_decision.status == SafetyStatus.SAFE_SHUTDOWN_ALERT
    assert assess_corr.motor_decision.fallback_triggered is True
