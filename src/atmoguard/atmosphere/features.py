"""Leak-free temporal lag, Fourier seasonality, and atmospheric physics features."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from atmoguard.atmosphere.dataset_builder import REGIONS


BASE_FEATURE_COLUMNS: List[str] = [
    # Strictly lagged target & criteria pollutant persistence
    "aqi_lag1",
    "aqi_lag2",
    "aqi_lag3",
    "aqi_lag7",
    "aqi_roll7_mean",
    "aqi_roll7_std",
    "aqi_roll14_mean",
    "aqi_diff_1d",
    "pm25_lag1",
    "pm10_lag1",
    "o3_lag1",
    "no2_lag1",
    # Meteorological & boundary-layer atmospheric physics predictors
    "temp_c",
    "humidity_pct",
    "wind_speed_ms",
    "precip_mm",
    "pbl_height_m",
    "ventilation_index_m2s",
    "log_ventilation_index",
    "wind_inv",
    "wet_washout_factor",
    # Cyclical Fourier seasonality & weekly anthropogenic rhythm
    "doy_sin1",
    "doy_cos1",
    "doy_sin2",
    "doy_cos2",
    "dow_sin",
    "dow_cos",
    "is_weekend",
]

REGION_DUMMY_COLUMNS: List[str] = [
    f"region_{name.lower().replace(' ', '_')}" for name in REGIONS
]


def get_feature_columns() -> List[str]:
    """Return ordered list of all model input feature names."""
    return BASE_FEATURE_COLUMNS + REGION_DUMMY_COLUMNS


def build_forecasting_frame(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Create a strictly leak-free forecasting feature table from cleaned multi-year data."""
    df = clean_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["region", "date"]).reset_index(drop=True)

    frames: List[pd.DataFrame] = []
    for _, grp in df.groupby("region", sort=True):
        g = grp.sort_values("date").copy()
        # Shift first so every rolling statistic uses strictly past observations (t-1 and earlier)
        aqi_prev = g["aqi"].shift(1)
        g["aqi_lag1"] = aqi_prev
        g["aqi_lag2"] = g["aqi"].shift(2)
        g["aqi_lag3"] = g["aqi"].shift(3)
        g["aqi_lag7"] = g["aqi"].shift(7)
        g["aqi_roll7_mean"] = aqi_prev.rolling(window=7, min_periods=3).mean()
        g["aqi_roll7_std"] = aqi_prev.rolling(window=7, min_periods=3).std().fillna(0.0)
        g["aqi_roll14_mean"] = aqi_prev.rolling(window=14, min_periods=5).mean()
        g["aqi_diff_1d"] = g["aqi"].shift(1) - g["aqi"].shift(2)

        g["pm25_lag1"] = g["pm25_ugm3"].shift(1)
        g["pm10_lag1"] = g["pm10_ugm3"].shift(1)
        g["o3_lag1"] = g["o3_ppb"].shift(1)
        g["no2_lag1"] = g["no2_ppb"].shift(1)
        frames.append(g)

    feat_df = pd.concat(frames, ignore_index=True)

    # Atmospheric physics nonlinear transforms
    vent = np.maximum(feat_df["ventilation_index_m2s"].to_numpy(dtype=np.float64), 100.0)
    feat_df["log_ventilation_index"] = np.log(vent)
    feat_df["wind_inv"] = 1.0 / np.maximum(feat_df["wind_speed_ms"].to_numpy(dtype=np.float64), 0.3)
    feat_df["wet_washout_factor"] = np.exp(-0.075 * np.minimum(feat_df["precip_mm"], 25.0))

    # Fourier harmonics for seasonal solar cycle & weekly commuter traffic cycle
    doy = feat_df["date"].dt.day_of_year.to_numpy(dtype=np.float64)
    dow = feat_df["date"].dt.day_of_week.to_numpy(dtype=np.float64)
    feat_df["doy_sin1"] = np.sin(2.0 * np.pi * doy / 365.25)
    feat_df["doy_cos1"] = np.cos(2.0 * np.pi * doy / 365.25)
    feat_df["doy_sin2"] = np.sin(4.0 * np.pi * doy / 365.25)
    feat_df["doy_cos2"] = np.cos(4.0 * np.pi * doy / 365.25)
    feat_df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feat_df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    feat_df["is_weekend"] = (dow >= 5).astype(np.float64)

    # Fixed schema one-hot encodings for regions
    for region_name, col_name in zip(REGIONS.keys(), REGION_DUMMY_COLUMNS):
        feat_df[col_name] = (feat_df["region"] == region_name).astype(np.float64)

    feat_df = feat_df.dropna(subset=BASE_FEATURE_COLUMNS + ["aqi"]).copy()
    feat_df = feat_df.sort_values(["date", "region"]).reset_index(drop=True)
    return feat_df
