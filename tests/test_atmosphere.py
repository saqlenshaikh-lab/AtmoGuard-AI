"""Tests for US EPA AQI, raw-to-clean auditing, and chronological AQI forecasting."""

from __future__ import annotations

from atmoguard.atmosphere.cleaning import PHYSICAL_BOUNDS, clean_air_quality_data
from atmoguard.atmosphere.dataset_builder import REGIONS, generate_raw_multiyear_dataset
from atmoguard.atmosphere.epa_aqi import compute_sub_index
from atmoguard.atmosphere.features import build_forecasting_frame
from atmoguard.atmosphere.forecasting import chronological_split, train_and_evaluate_forecasters


def test_epa_breakpoints_and_cleaning_pipeline() -> None:
    assert compute_sub_index("pm25_ugm3", 9.0) == 50.0
    assert compute_sub_index("pm25_ugm3", 35.4) == 100.0

    raw_df = generate_raw_multiyear_dataset("2021-01-01", "2022-12-31", seed=12, inject_dirty_artifacts=True)
    clean_df, audit = clean_air_quality_data(raw_df)
    assert len(clean_df) == 730 * len(REGIONS)
    assert audit["remaining_missing_cells"] == 0
    assert audit["duplicates_removed"] > 0
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        assert (clean_df[col] >= lo).all() and (clean_df[col] <= hi).all()


def test_chronological_aqi_forecasting_beats_persistence() -> None:
    raw_df = generate_raw_multiyear_dataset("2020-01-01", "2024-12-31", seed=2024, inject_dirty_artifacts=False)
    clean_df, _ = clean_air_quality_data(raw_df)
    feat_df = build_forecasting_frame(clean_df)
    tr, va, te = chronological_split(feat_df)
    assert tr["date"].max() < va["date"].min() < te["date"].min()

    bench = train_and_evaluate_forecasters(feat_df, seed=42)
    best = bench.metrics_test[bench.best_model_name]
    pers = bench.metrics_test["Persistence_Baseline"]
    assert best["rmse"] < pers["rmse"]
    assert best["r2"] > 0.60
