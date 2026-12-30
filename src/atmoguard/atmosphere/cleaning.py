"""Reproducible raw-to-clean air quality data pipeline with structured audit logging."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from atmoguard.atmosphere.dataset_builder import REGIONS
from atmoguard.atmosphere.epa_aqi import compute_composite_aqi_df


PHYSICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "temp_c": (-40.0, 55.0),
    "humidity_pct": (1.0, 100.0),
    "wind_speed_ms": (0.1, 35.0),
    "precip_mm": (0.0, 300.0),
    "pbl_height_m": (80.0, 4000.0),
    "pm25_ugm3": (0.0, 500.0),
    "pm10_ugm3": (0.0, 650.0),
    "no2_ppb": (0.0, 350.0),
    "so2_ppb": (0.0, 250.0),
    "co_ppm": (0.0, 25.0),
    "o3_ppb": (0.0, 250.0),
}

CANONICAL_REGION_MAP: Dict[str, str] = {name.lower(): name for name in REGIONS}

SEASON_MAP: Dict[int, str] = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Autumn",
    10: "Autumn",
    11: "Autumn",
}


def clean_air_quality_data(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Clean, validate, impute, and recompute authoritative EPA AQI on multi-year records."""
    df = raw_df.copy()
    raw_row_count = int(len(df))
    raw_missing_cells = int(df.isna().sum().sum())

    # 1. Normalize region names (strip whitespace & fix casing)
    raw_regions = df["region"].astype(str)
    normalized_regions = raw_regions.str.strip().str.lower().map(CANONICAL_REGION_MAP)
    region_fixes = int((raw_regions != normalized_regions).sum())
    df["region"] = normalized_regions.fillna(raw_regions.str.strip())

    # 2. Parse mixed date formats robustly
    raw_date_strs = df["date"].astype(str)
    mixed_date_count = int(raw_date_strs.str.contains("/", regex=False).sum())
    df["date"] = pd.to_datetime(raw_date_strs, format="mixed", errors="coerce")
    invalid_dates_dropped = int(df["date"].isna().sum())
    df = df.dropna(subset=["date", "region"]).copy()

    # 3. Deduplicate on (region, date), preserving the record with fewest missing fields
    df["_non_null_score"] = df.notna().sum(axis=1)
    df = df.sort_values(["region", "date", "_non_null_score"], ascending=[True, True, False])
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["region", "date"], keep="first").drop(columns=["_non_null_score"])
    duplicates_removed = int(before_dedup - len(df))

    # 4. Detect and quarantine negative zero-drift & unphysical upper-bound glitches
    negative_drift_corrected = 0
    upper_outliers_flagged = 0
    per_column_anomalies: Dict[str, Dict[str, int]] = {}

    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        neg_mask = (series < lo) if lo == 0.0 else (series < lo)
        hi_mask = series > hi
        n_neg = int(neg_mask.sum())
        n_hi = int(hi_mask.sum())
        negative_drift_corrected += n_neg
        upper_outliers_flagged += n_hi
        per_column_anomalies[col] = {
            "below_physical_min": n_neg,
            "above_physical_max": n_hi,
            "initial_missing": int(series.isna().sum()),
        }
        # Set invalid readings to NaN for time-consistent regional interpolation
        series = series.mask(neg_mask | hi_mask, np.nan)
        df[col] = series

    # 5. Region-ordered temporal interpolation + seasonal-median fallback
    df = df.sort_values(["region", "date"]).reset_index(drop=True)
    df["month"] = df["date"].dt.month
    numeric_cols = [c for c in PHYSICAL_BOUNDS if c in df.columns]
    missing_before_imputation = int(df[numeric_cols].isna().sum().sum())

    def _interpolate_group(group: pd.DataFrame) -> pd.DataFrame:
        g = group.set_index("date")
        for col in numeric_cols:
            if g[col].isna().any():
                g[col] = g[col].interpolate(method="time", limit=5, limit_direction="both")
        return g.reset_index()

    # Apply groupwise time interpolation cleanly without pandas deprecation warnings
    imputed_groups = [_interpolate_group(grp) for _, grp in df.groupby("region", sort=True)]
    df = pd.concat(imputed_groups, ignore_index=True)

    # Residual fallback via (region, month) median if long outage remains
    for col in numeric_cols:
        if df[col].isna().any():
            medians = df.groupby(["region", "month"])[col].transform("median")
            df[col] = df[col].fillna(medians).fillna(df[col].median())

    # Enforce physical mass consistency: PM10 >= PM2.5 (coarse + fine >= fine)
    pm_inversions_fixed = int((df["pm10_ugm3"] < df["pm25_ugm3"]).sum())
    df["pm10_ugm3"] = np.maximum(df["pm10_ugm3"], df["pm25_ugm3"] * 1.05)

    # 6. Derived atmospheric physics & calendar features
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day_of_year"] = df["date"].dt.day_of_year
    df["day_of_week"] = df["date"].dt.day_of_week
    df["season"] = df["month"].map(SEASON_MAP)
    df["ventilation_index_m2s"] = np.round(df["wind_speed_ms"] * df["pbl_height_m"], 1)

    # 7. Recompute authoritative US EPA AQI, sub-indices, dominant pollutant, and health category
    df = compute_composite_aqi_df(df)
    df = df.sort_values(["date", "region"]).reset_index(drop=True)

    audit_report: Dict[str, object] = {
        "raw_rows": raw_row_count,
        "clean_rows": int(len(df)),
        "regions_count": int(df["region"].nunique()),
        "date_range": {
            "start": df["date"].min().strftime("%Y-%m-%d"),
            "end": df["date"].max().strftime("%Y-%m-%d"),
        },
        "region_string_fixes": region_fixes,
        "mixed_date_formats_standardized": mixed_date_count,
        "invalid_dates_dropped": invalid_dates_dropped,
        "duplicates_removed": duplicates_removed,
        "negative_drift_values_repaired": negative_drift_corrected,
        "upper_bound_glitches_repaired": upper_outliers_flagged,
        "pm10_pm25_consistency_fixes": pm_inversions_fixed,
        "raw_missing_cells": raw_missing_cells,
        "cells_imputed_total": missing_before_imputation,
        "remaining_missing_cells": int(df[numeric_cols + ["aqi"]].isna().sum().sum()),
        "per_column_anomalies": per_column_anomalies,
    }
    return df, audit_report
