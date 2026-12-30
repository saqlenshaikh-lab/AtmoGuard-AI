"""Tests for rotating equipment ML fault stress tests (>92%) and fail-safe shutdown rules."""

from __future__ import annotations

import numpy as np

from atmoguard.equipment.fallback import FallbackRuleEngine, SafetyStatus
from atmoguard.equipment.features import extract_features_batch
from atmoguard.equipment.physics_simulator import (
    apply_sensor_corruption,
    generate_labeled_dataset,
    simulate_sensor_window,
)
from atmoguard.equipment.pipeline import evaluate_stress_suite, train_and_select_model


def test_equipment_ml_exceeds_92_percent_and_100_percent_shutdown_recall() -> None:
    wins = generate_labeled_dataset(samples_per_class=140, seed=42)
    df = extract_features_batch(wins, include_label=True)
    bench = train_and_select_model(df, seed=42, cv_folds=3)

    stress = evaluate_stress_suite(bench.best_pipeline, seed=2025, samples_per_class=35)
    assert stress["overall_stress_accuracy"] >= 0.92
    assert stress["fallback_safety_audit"]["overall_shutdown_recall"] == 1.0


def test_fallback_rules_trigger_on_missing_and_overtemp() -> None:
    rng = np.random.default_rng(7)
    engine = FallbackRuleEngine()
    base = simulate_sensor_window("normal", rng=rng)

    missing = apply_sensor_corruption(base, rng=rng, dropout_fraction=0.30)
    assert engine.assess_sensor_health(missing).is_healthy is False

    overtemp = apply_sensor_corruption(base, rng=rng, temp_offset_c=65.0)
    report = engine.assess_sensor_health(overtemp)
    assert "CRITICAL_TEMPERATURE_LIMIT" in report.triggered_rules
    assert engine.evaluate_ml_fallback(report, "normal", 0.95)["status"] == SafetyStatus.SAFE_SHUTDOWN_ALERT
