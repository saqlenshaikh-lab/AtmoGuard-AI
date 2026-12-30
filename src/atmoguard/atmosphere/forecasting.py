"""Chronological Scikit-learn AQI forecasting models, evaluation, and scenario simulation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from atmoguard.atmosphere.dataset_builder import REGIONS
from atmoguard.atmosphere.epa_aqi import aqi_to_category, aqi_to_color
from atmoguard.atmosphere.features import REGION_DUMMY_COLUMNS, get_feature_columns


@dataclass
class ForecastBenchmarkResult:
    """Complete chronological benchmark outputs for AQI regression models."""

    best_model_name: str
    models: Dict[str, Pipeline]
    metrics_test: Dict[str, Dict[str, float]]
    metrics_val: Dict[str, Dict[str, float]]
    per_region_test_metrics: Dict[str, Dict[str, float]]
    feature_importances: Dict[str, float]
    residual_interval_halfwidth_90: float
    test_predictions_df: pd.DataFrame


def build_regression_candidates(seed: int = 42) -> Dict[str, Pipeline]:
    """Construct Scikit-learn regression pipelines for next-day AQI forecasting."""
    return {
        "Ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=12.0)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                (
                    "reg",
                    RandomForestRegressor(
                        n_estimators=220,
                        max_depth=16,
                        min_samples_leaf=3,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "GradientBoosting": Pipeline(
            [
                (
                    "reg",
                    GradientBoostingRegressor(
                        n_estimators=240,
                        learning_rate=0.055,
                        max_depth=4,
                        subsample=0.85,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                (
                    "reg",
                    HistGradientBoostingRegressor(
                        max_iter=260,
                        learning_rate=0.05,
                        max_depth=6,
                        min_samples_leaf=18,
                        l2_regularization=1.5,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, baseline_rmse: float) -> Dict[str, float]:
    """Compute MAE, RMSE, R^2, MAPE, and forecast skill score vs. persistence."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1.0))) * 100.0)
    skill = float(1.0 - (rmse / max(baseline_rmse, 1e-6)))
    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2),
        "skill_vs_persistence": round(skill, 4),
    }


def chronological_split(
    feat_df: pd.DataFrame,
    val_year: int = 2023,
    test_year: int = 2024,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split forecasting frame strictly chronologically without temporal leakage."""
    years = pd.to_datetime(feat_df["date"]).dt.year
    train_df = feat_df[years < val_year].copy()
    val_df = feat_df[years == val_year].copy()
    test_df = feat_df[years >= test_year].copy()
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(
            "Chronological split produced an empty partition. Ensure multi-year dates cover train/val/test."
        )
    return train_df, val_df, test_df


def train_and_evaluate_forecasters(
    feat_df: pd.DataFrame,
    seed: int = 42,
    val_year: int = 2023,
    test_year: int = 2024,
) -> ForecastBenchmarkResult:
    """Train Scikit-learn regression models on 2019-2022, select on 2023, evaluate on 2024."""
    feature_cols = get_feature_columns()
    train_df, val_df, test_df = chronological_split(feat_df, val_year=val_year, test_year=test_year)

    X_train, y_train = train_df[feature_cols], train_df["aqi"].to_numpy(dtype=np.float64)
    X_val, y_val = val_df[feature_cols], val_df["aqi"].to_numpy(dtype=np.float64)
    X_test, y_test = test_df[feature_cols], test_df["aqi"].to_numpy(dtype=np.float64)

    # Naive persistence baseline: AQI_hat(t) = AQI(t - 1)
    pers_val_pred = val_df["aqi_lag1"].to_numpy(dtype=np.float64)
    pers_test_pred = test_df["aqi_lag1"].to_numpy(dtype=np.float64)
    pers_val_rmse = float(np.sqrt(mean_squared_error(y_val, pers_val_pred)))
    pers_test_rmse = float(np.sqrt(mean_squared_error(y_test, pers_test_pred)))

    metrics_val: Dict[str, Dict[str, float]] = {
        "Persistence_Baseline": _regression_metrics(y_val, pers_val_pred, pers_val_rmse)
    }
    metrics_test: Dict[str, Dict[str, float]] = {
        "Persistence_Baseline": _regression_metrics(y_test, pers_test_pred, pers_test_rmse)
    }

    candidates = build_regression_candidates(seed=seed)
    fitted_models: Dict[str, Pipeline] = {}
    val_residuals: Dict[str, np.ndarray] = {}

    best_name = ""
    best_val_rmse = float("inf")

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe
        pred_val = np.clip(pipe.predict(X_val), 0.0, 500.0)
        pred_test = np.clip(pipe.predict(X_test), 0.0, 500.0)

        metrics_val[name] = _regression_metrics(y_val, pred_val, pers_val_rmse)
        metrics_test[name] = _regression_metrics(y_test, pred_test, pers_test_rmse)
        val_residuals[name] = np.abs(y_val - pred_val)

        if metrics_val[name]["rmse"] < best_val_rmse:
            best_val_rmse = metrics_val[name]["rmse"]
            best_name = name

    # Empirical 90% prediction interval half-width calibrated strictly on 2023 validation residuals
    q90 = float(np.quantile(val_residuals[best_name], 0.90))

    # Refit best model & all models on train+val? Keep train-only for pure test consistency,
    # and store test predictions for every model so dashboard can interactively switch models!
    pred_frame = test_df[["date", "region", "season", "aqi", "dominant_pollutant", "aqi_lag1"]].copy()
    pred_frame = pred_frame.rename(columns={"aqi": "actual_aqi", "aqi_lag1": "pred_Persistence_Baseline"})
    for name, model in fitted_models.items():
        pred_frame[f"pred_{name}"] = np.round(np.clip(model.predict(X_test), 0.0, 500.0), 2)

    best_pred_col = f"pred_{best_name}"
    pred_frame["pred_best"] = pred_frame[best_pred_col]
    pred_frame["pred_lower_90"] = np.round(np.clip(pred_frame["pred_best"] - q90, 0.0, 500.0), 2)
    pred_frame["pred_upper_90"] = np.round(np.clip(pred_frame["pred_best"] + q90, 0.0, 500.0), 2)
    pred_frame["residual"] = np.round(pred_frame["actual_aqi"] - pred_frame["pred_best"], 2)

    # Per-region held-out 2024 metrics for the best model
    per_region: Dict[str, Dict[str, float]] = {}
    for region, grp in pred_frame.groupby("region", sort=True):
        y_r = grp["actual_aqi"].to_numpy(dtype=np.float64)
        p_r = grp["pred_best"].to_numpy(dtype=np.float64)
        pers_r = grp["pred_Persistence_Baseline"].to_numpy(dtype=np.float64)
        pers_r_rmse = float(np.sqrt(mean_squared_error(y_r, pers_r)))
        per_region[str(region)] = _regression_metrics(y_r, p_r, pers_r_rmse)

    # Feature importances from best model (fallback to GradientBoosting if HistGBR/Ridge)
    best_reg = fitted_models[best_name].named_steps["reg"]
    if hasattr(best_reg, "feature_importances_"):
        raw_imp = best_reg.feature_importances_
    else:
        raw_imp = fitted_models["GradientBoosting"].named_steps["reg"].feature_importances_

    importances = {
        col: round(float(val), 5)
        for col, val in sorted(zip(feature_cols, raw_imp), key=lambda kv: kv[1], reverse=True)
    }

    return ForecastBenchmarkResult(
        best_model_name=best_name,
        models=fitted_models,
        metrics_test=metrics_test,
        metrics_val=metrics_val,
        per_region_test_metrics=per_region,
        feature_importances=importances,
        residual_interval_halfwidth_90=round(q90, 2),
        test_predictions_df=pred_frame.reset_index(drop=True),
    )


def predict_single_scenario(
    model: Pipeline,
    region: str,
    month: int,
    is_weekend: bool,
    temp_c: float,
    humidity_pct: float,
    wind_speed_ms: float,
    precip_mm: float,
    pbl_height_m: float,
    yesterday_aqi: float,
    rolling_7d_aqi: float,
    yesterday_pm25: float,
    yesterday_o3: float,
    interval_halfwidth_90: float = 12.0,
) -> Dict[str, object]:
    """Run live what-if atmospheric scenario AQI forecasting for the Streamlit dashboard."""
    doy = float((month - 1) * 30.4 + 15.0)
    dow = 5.0 if is_weekend else 2.0
    vent = max(wind_speed_ms * pbl_height_m, 100.0)

    row: Dict[str, float] = {
        "aqi_lag1": yesterday_aqi,
        "aqi_lag2": 0.6 * yesterday_aqi + 0.4 * rolling_7d_aqi,
        "aqi_lag3": 0.4 * yesterday_aqi + 0.6 * rolling_7d_aqi,
        "aqi_lag7": rolling_7d_aqi,
        "aqi_roll7_mean": rolling_7d_aqi,
        "aqi_roll7_std": max(abs(yesterday_aqi - rolling_7d_aqi) * 0.6, 4.5),
        "aqi_roll14_mean": rolling_7d_aqi,
        "aqi_diff_1d": yesterday_aqi - rolling_7d_aqi,
        "pm25_lag1": yesterday_pm25,
        "pm10_lag1": yesterday_pm25 * 2.1,
        "o3_lag1": yesterday_o3,
        "no2_lag1": max(10.0, yesterday_pm25 * 1.45),
        "temp_c": temp_c,
        "humidity_pct": humidity_pct,
        "wind_speed_ms": wind_speed_ms,
        "precip_mm": precip_mm,
        "pbl_height_m": pbl_height_m,
        "ventilation_index_m2s": vent,
        "log_ventilation_index": float(np.log(vent)),
        "wind_inv": 1.0 / max(wind_speed_ms, 0.3),
        "wet_washout_factor": float(np.exp(-0.075 * min(precip_mm, 25.0))),
        "doy_sin1": float(np.sin(2.0 * np.pi * doy / 365.25)),
        "doy_cos1": float(np.cos(2.0 * np.pi * doy / 365.25)),
        "doy_sin2": float(np.sin(4.0 * np.pi * doy / 365.25)),
        "doy_cos2": float(np.cos(4.0 * np.pi * doy / 365.25)),
        "dow_sin": float(np.sin(2.0 * np.pi * dow / 7.0)),
        "dow_cos": float(np.cos(2.0 * np.pi * dow / 7.0)),
        "is_weekend": 1.0 if is_weekend else 0.0,
    }
    for reg_name, col_name in zip(REGIONS.keys(), REGION_DUMMY_COLUMNS):
        row[col_name] = 1.0 if reg_name == region else 0.0

    X_row = pd.DataFrame([row], columns=get_feature_columns())
    pred = float(np.clip(model.predict(X_row)[0], 0.0, 500.0))
    lo = float(np.clip(pred - interval_halfwidth_90, 0.0, 500.0))
    hi = float(np.clip(pred + interval_halfwidth_90, 0.0, 500.0))

    return {
        "predicted_aqi": round(pred, 1),
        "lower_90": round(lo, 1),
        "upper_90": round(hi, 1),
        "category": aqi_to_category(pred),
        "color": aqi_to_color(pred),
        "ventilation_index_m2s": round(vent, 1),
    }


def save_forecast_bundle(result: ForecastBenchmarkResult, path: str | Path) -> Path:
    """Serialize trained forecasting models and calibration metadata."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "best_model_name": result.best_model_name,
        "models": result.models,
        "metrics_test": result.metrics_test,
        "metrics_val": result.metrics_val,
        "per_region_test_metrics": result.per_region_test_metrics,
        "feature_importances": result.feature_importances,
        "residual_interval_halfwidth_90": result.residual_interval_halfwidth_90,
    }
    joblib.dump(payload, out)
    return out


def load_forecast_bundle(path: str | Path) -> Dict[str, object]:
    """Load persisted forecasting bundle from disk."""
    return joblib.load(Path(path))
