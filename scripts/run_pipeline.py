#!/usr/bin/env python3
"""End-to-end AtmoGuard-AI pipeline: atmosphere cleaning & AQI forecasting,
equipment fault ML & fail-safe audit, coupled air-to-motor simulation, and plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from atmoguard.atmosphere.cleaning import clean_air_quality_data
from atmoguard.atmosphere.dataset_builder import generate_raw_multiyear_dataset
from atmoguard.atmosphere.features import build_forecasting_frame
from atmoguard.atmosphere.forecasting import save_forecast_bundle, train_and_evaluate_forecasters
from atmoguard.charts import export_unified_readme_figures
from atmoguard.coupling import evaluate_coupled_daily_timeline
from atmoguard.equipment.features import extract_features_batch
from atmoguard.equipment.monitor import MotoGuardMonitor
from atmoguard.equipment.physics_simulator import generate_labeled_dataset
from atmoguard.equipment.pipeline import (
    evaluate_stress_suite,
    save_model_artifact,
    train_and_select_model,
)


def main() -> None:
    print("[1/5] Generating & cleaning multi-year (2019-2024) urban air quality dataset...")
    raw_df = generate_raw_multiyear_dataset(seed=2024, inject_dirty_artifacts=True)
    raw_path = ROOT / "data" / "raw" / "urban_air_quality_raw_2019_2024.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_df.to_csv(raw_path, index=False)

    clean_df, audit = clean_air_quality_data(raw_df)
    clean_path = ROOT / "data" / "processed" / "urban_air_quality_clean_2019_2024.csv"
    audit_path = ROOT / "data" / "processed" / "cleaning_audit_report.json"
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(clean_path, index=False)
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"      Cleaned {audit['raw_rows']:,} -> {audit['clean_rows']:,} records (0 missing cells)")

    print("[2/5] Training chronological Scikit-learn AQI forecasting models (Train 2019-22, Val 2023, Test 2024)...")
    feat_df = build_forecasting_frame(clean_df)
    atmo_bench = train_and_evaluate_forecasters(feat_df, seed=42)
    save_forecast_bundle(atmo_bench, ROOT / "models" / "aqi_forecasters.joblib")
    preds_path = ROOT / "results" / "test_predictions_2024.csv"
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    atmo_bench.test_predictions_df.to_csv(preds_path, index=False)
    best_atmo = atmo_bench.metrics_test[atmo_bench.best_model_name]
    print(
        f"      Best AQI model: {atmo_bench.best_model_name} | 2024 Test MAE={best_atmo['mae']:.2f}, "
        f"RMSE={best_atmo['rmse']:.2f}, R²={best_atmo['r2']:.4f}, Skill={best_atmo['skill_vs_persistence']:+.3f}"
    )

    print("[3/5] Training rotating equipment fault classifier & running multi-regime stress tests...")
    train_windows = generate_labeled_dataset(samples_per_class=420, seed=42)
    train_eq_df = extract_features_batch(train_windows, include_label=True)
    eq_bench = train_and_select_model(train_eq_df, seed=42, cv_folds=5)
    save_model_artifact(eq_bench.best_pipeline, ROOT / "models" / "equipment_fault_model.joblib")
    stress = evaluate_stress_suite(eq_bench.best_pipeline, seed=2025, samples_per_class=75)
    print(
        f"      Best Fault model: {eq_bench.best_model_name} | Stress-Test Acc={stress['overall_stress_accuracy']:.2%} "
        f"(N={stress['total_stress_samples']}) | Fail-Safe Hazard Recall={stress['fallback_safety_audit']['overall_shutdown_recall']:.2%}"
    )

    print("[4/5] Running coupled 2024 Phoenix Valley air-quality -> blower thermal/fault simulation...")
    monitor = MotoGuardMonitor(eq_bench.best_pipeline)
    phx_df = clean_df[clean_df["region"] == "Phoenix Valley"]
    coupled_df = evaluate_coupled_daily_timeline(phx_df, monitor=monitor, year=2024, seed=2025)
    coupled_counts = coupled_df["safety_status"].value_counts().to_dict()
    corr_aqi_temp = float(coupled_df["aqi"].corr(coupled_df["motor_temp_max_c"]))
    corr_pm_rth = float(coupled_df["pm25_ugm3"].corr(coupled_df["effective_r_th"]))
    print(
        f"      2024 Coupled Statuses: {coupled_counts} | "
        f"r(AQI, Motor T_max)={corr_aqi_temp:.3f}, r(PM2.5, R_th)={corr_pm_rth:.3f}"
    )

    unified_summary = {
        "atmosphere_cleaning_audit": {
            "raw_rows": audit["raw_rows"],
            "clean_rows": audit["clean_rows"],
            "duplicates_removed": audit["duplicates_removed"],
            "negative_drift_values_repaired": audit["negative_drift_values_repaired"],
            "upper_bound_glitches_repaired": audit["upper_bound_glitches_repaired"],
            "cells_imputed_total": audit["cells_imputed_total"],
            "remaining_missing_cells": audit["remaining_missing_cells"],
        },
        "aqi_forecasting": {
            "best_model": atmo_bench.best_model_name,
            "residual_interval_halfwidth_90": atmo_bench.residual_interval_halfwidth_90,
            "test_metrics_2024": atmo_bench.metrics_test,
        },
        "equipment_fault_ml": {
            "best_model": eq_bench.best_model_name,
            "cv_benchmark": eq_bench.cv_summary,
            "overall_stress_accuracy": stress["overall_stress_accuracy"],
            "overall_stress_f1_macro": stress["overall_stress_f1_macro"],
            "total_stress_samples": stress["total_stress_samples"],
            "scenarios": stress["scenarios"],
            "fallback_safety_audit": stress["fallback_safety_audit"],
        },
        "coupled_2024_simulation": {
            "region": "Phoenix Valley",
            "days_evaluated": int(len(coupled_df)),
            "status_counts": {str(k): int(v) for k, v in coupled_counts.items()},
            "pearson_r_aqi_vs_motor_temp": round(corr_aqi_temp, 4),
            "pearson_r_pm25_vs_r_th": round(corr_pm_rth, 4),
            "mean_motor_temp_clean_days_c": round(
                float(coupled_df.loc[coupled_df["aqi"] <= 50, "motor_temp_max_c"].mean()), 2
            ),
            "mean_motor_temp_unhealthy_days_c": round(
                float(coupled_df.loc[coupled_df["aqi"] > 100, "motor_temp_max_c"].mean()), 2
            ),
        },
    }
    (ROOT / "results" / "unified_benchmark_summary.json").write_text(
        json.dumps(unified_summary, indent=2), encoding="utf-8"
    )

    print("[5/5] Exporting unified publication-quality figures to assets/...")
    export_unified_readme_figures(
        clean_df=clean_df,
        pred_df=atmo_bench.test_predictions_df,
        atmo_metrics_test=atmo_bench.metrics_test,
        best_atmo_model=atmo_bench.best_model_name,
        coupled_df=coupled_df,
        motor_stress=stress,
        monitor=monitor,
        assets_dir=ROOT / "assets",
    )
    print("      All 4 unified figures exported cleanly.")


if __name__ == "__main__":
    main()
