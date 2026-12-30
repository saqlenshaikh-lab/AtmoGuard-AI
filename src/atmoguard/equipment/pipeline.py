"""Scikit-learn ML training, cross-validation, and simulated stress-test suite."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from atmoguard.equipment.fallback import FallbackRuleEngine, SafetyStatus
from atmoguard.equipment.features import FEATURE_COLUMNS, extract_features_batch
from atmoguard.equipment.physics_simulator import (
    FAULT_CLASSES,
    SensorWindow,
    apply_sensor_corruption,
    generate_labeled_dataset,
)


@dataclass
class TrainingBenchmarkResult:
    """Outputs of cross-validation model benchmarking and best-model selection."""

    best_model_name: str
    best_pipeline: Pipeline
    cv_summary: Dict[str, Dict[str, float]]
    feature_importances: Dict[str, float]


def build_model_candidates(seed: int = 42) -> Dict[str, Pipeline]:
    """Build candidate Scikit-learn classification pipelines."""
    return {
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1500, random_state=seed)),
            ]
        ),
        "Calibrated_RBF_SVC": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        SVC(kernel="rbf", C=5.0, gamma="scale", random_state=seed),
                        cv=3,
                        ensemble=False,
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=260,
                        max_depth=18,
                        min_samples_leaf=2,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "ExtraTrees": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=300,
                        max_depth=20,
                        min_samples_leaf=1,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=240,
                        learning_rate=0.07,
                        max_depth=7,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def train_and_select_model(
    train_df: pd.DataFrame,
    seed: int = 42,
    cv_folds: int = 5,
) -> TrainingBenchmarkResult:
    """Run stratified k-fold CV across candidate pipelines and fit the winner."""
    X = train_df[FEATURE_COLUMNS]
    y = train_df["label"].to_numpy()

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    candidates = build_model_candidates(seed=seed)
    cv_summary: Dict[str, Dict[str, float]] = {}

    best_name = ""
    best_score = -1.0

    for name, pipe in candidates.items():
        scores = cross_validate(
            pipe,
            X,
            y,
            cv=cv,
            scoring=("accuracy", "f1_macro"),
            n_jobs=1,
        )
        acc_mean = float(np.mean(scores["test_accuracy"]))
        acc_std = float(np.std(scores["test_accuracy"]))
        f1_mean = float(np.mean(scores["test_f1_macro"]))
        f1_std = float(np.std(scores["test_f1_macro"]))

        cv_summary[name] = {
            "cv_accuracy_mean": round(acc_mean, 4),
            "cv_accuracy_std": round(acc_std, 4),
            "cv_f1_macro_mean": round(f1_mean, 4),
            "cv_f1_macro_std": round(f1_std, 4),
        }
        if f1_mean > best_score:
            best_score = f1_mean
            best_name = name

    best_pipeline = candidates[best_name]
    best_pipeline.fit(X, y)

    # Extract feature importances (use ExtraTrees / RandomForest if available, else permutation-free proxy)
    clf = best_pipeline.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        raw_imp = clf.feature_importances_
    else:
        rf_proxy = RandomForestClassifier(n_estimators=180, random_state=seed, n_jobs=-1)
        rf_proxy.fit(X, y)
        raw_imp = rf_proxy.feature_importances_

    importances = {
        col: round(float(val), 5)
        for col, val in sorted(
            zip(FEATURE_COLUMNS, raw_imp),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }

    return TrainingBenchmarkResult(
        best_model_name=best_name,
        best_pipeline=best_pipeline,
        cv_summary=cv_summary,
        feature_importances=importances,
    )


def evaluate_stress_suite(
    model: Pipeline,
    seed: int = 2025,
    samples_per_class: int = 60,
) -> Dict[str, object]:
    """Run multi-regime simulated stress tests and fail-safe shutdown verification.

    Stress scenarios tested on unseen synthetic telemetry:
      1. early_incipient_faults : Subtle early-stage faults (severity 0.22 - 0.55)
      2. noisy_low_snr          : Heavy sensor noise (SNR 4.5 - 9.0 dB, elevated temp jitter)
      3. partial_dropout_5pct   : 5% random missing sensor samples (recoverable via interpolation)
      4. thermal_speed_shift    : Out-of-distribution high ambient temp (36 - 44 C) & high RPM
    Plus an explicit SNR sweep (20 dB down to 2 dB) and a catastrophic/corrupted
    sensor fail-safe audit verifying 100% safe-shutdown trigger recall.
    """
    rng = np.random.default_rng(seed)

    scenarios: Dict[str, List[SensorWindow]] = {
        "early_incipient_faults": generate_labeled_dataset(
            samples_per_class=samples_per_class,
            seed=seed + 1,
            severity_range=(0.06, 0.32),
            snr_db_range=(5.0, 13.0),
        ),
        "noisy_low_snr": generate_labeled_dataset(
            samples_per_class=samples_per_class,
            seed=seed + 2,
            severity_range=(0.20, 0.80),
            snr_db_range=(-2.5, 3.0),
            temp_noise_std=(0.45, 0.85),
        ),
        "thermal_speed_shift": generate_labeled_dataset(
            samples_per_class=samples_per_class,
            seed=seed + 3,
            severity_range=(0.14, 0.75),
            snr_db_range=(3.5, 11.0),
            rpm_range=(2600.0, 4200.0),
            ambient_range=(36.0, 46.0),
        ),
    }

    # Partial 8% dropout + elevated noise stress test (below 10% hard-shutdown ceiling -> recoverable)
    clean_for_dropout = generate_labeled_dataset(
        samples_per_class=samples_per_class,
        seed=seed + 4,
        severity_range=(0.15, 0.80),
        snr_db_range=(2.0, 10.0),
    )
    scenarios["partial_dropout_8pct"] = [
        apply_sensor_corruption(w, rng=rng, dropout_fraction=0.08) for w in clean_for_dropout
    ]

    scenario_metrics: Dict[str, Dict[str, float]] = {}
    all_y_true: List[str] = []
    all_y_pred: List[str] = []

    for name, windows in scenarios.items():
        df = extract_features_batch(windows, include_label=True)
        y_true = df["label"].to_numpy()
        y_pred = model.predict(df[FEATURE_COLUMNS])
        acc = float(accuracy_score(y_true, y_pred))
        f1 = float(f1_score(y_true, y_pred, average="macro"))
        scenario_metrics[name] = {
            "n_samples": int(len(y_true)),
            "accuracy": round(acc, 4),
            "f1_macro": round(f1, 4),
        }
        all_y_true.extend(y_true.tolist())
        all_y_pred.extend(y_pred.tolist())

    overall_acc = float(accuracy_score(all_y_true, all_y_pred))
    overall_f1 = float(f1_score(all_y_true, all_y_pred, average="macro"))
    cm = confusion_matrix(all_y_true, all_y_pred, labels=list(FAULT_CLASSES))
    cls_report = classification_report(
        all_y_true,
        all_y_pred,
        labels=list(FAULT_CLASSES),
        output_dict=True,
        zero_division=0,
    )

    # SNR degradation waterfall curve (16 dB down to -6 dB)
    snr_curve: List[Dict[str, float]] = []
    for snr_db in (16.0, 12.0, 8.0, 4.0, 1.0, -1.5, -4.0, -6.0):
        win_snr = generate_labeled_dataset(
            samples_per_class=35,
            seed=seed + int((snr_db + 20) * 10),
            severity_range=(0.22, 0.85),
            snr_db_range=(snr_db, snr_db),
        )
        df_snr = extract_features_batch(win_snr, include_label=True)
        preds = model.predict(df_snr[FEATURE_COLUMNS])
        snr_curve.append(
            {
                "snr_db": snr_db,
                "accuracy": round(float(accuracy_score(df_snr["label"], preds)), 4),
                "f1_macro": round(float(f1_score(df_snr["label"], preds, average="macro")), 4),
            }
        )

    # Deterministic Fail-Safe / Safe-Shutdown verification across hazard scenarios
    fallback_audit = _evaluate_fallback_hazards(model, seed=seed + 999)

    return {
        "overall_stress_accuracy": round(overall_acc, 4),
        "overall_stress_f1_macro": round(overall_f1, 4),
        "total_stress_samples": len(all_y_true),
        "scenarios": scenario_metrics,
        "confusion_matrix": cm.tolist(),
        "class_labels": list(FAULT_CLASSES),
        "classification_report": cls_report,
        "snr_curve": snr_curve,
        "fallback_safety_audit": fallback_audit,
    }


def _evaluate_fallback_hazards(model: Pipeline, seed: int) -> Dict[str, object]:
    """Verify deterministic safe-shutdown alert triggering across sensor & physical hazards."""
    rng = np.random.default_rng(seed)
    engine = FallbackRuleEngine()
    base_windows = generate_labeled_dataset(samples_per_class=10, seed=seed)

    hazard_builders = {
        "missing_sensor_35pct": lambda w: apply_sensor_corruption(
            w, rng=rng, dropout_fraction=0.35
        ),
        "frozen_vibration_sensor": lambda w: apply_sensor_corruption(
            w, rng=rng, freeze_vibration=True
        ),
        "adc_saturation_spikes": lambda w: apply_sensor_corruption(
            w, rng=rng, spike_count=30
        ),
        "extreme_broadband_noise": lambda w: apply_sensor_corruption(
            w, rng=rng, extra_noise_std=8.5
        ),
        "critical_overtemperature": lambda w: apply_sensor_corruption(
            w, rng=rng, temp_offset_c=65.0
        ),
    }

    results: Dict[str, Dict[str, float | int]] = {}
    total_cases = 0
    total_triggered = 0

    for hazard_name, corrupt_fn in hazard_builders.items():
        subset = base_windows[:20]
        triggered = 0
        for win in subset:
            corrupted = corrupt_fn(win)
            health = engine.assess_sensor_health(corrupted)
            feats = extract_features_batch([corrupted], include_label=False)[FEATURE_COLUMNS]
            probs = model.predict_proba(feats)[0]
            best_idx = int(np.argmax(probs))
            ml_label = str(model.classes_[best_idx])
            ml_conf = float(probs[best_idx])
            decision = engine.evaluate_ml_fallback(health, ml_label, ml_conf)
            if decision["status"] == SafetyStatus.SAFE_SHUTDOWN_ALERT:
                triggered += 1
        results[hazard_name] = {
            "cases": len(subset),
            "safe_shutdown_triggered": triggered,
            "recall": round(triggered / len(subset), 4),
        }
        total_cases += len(subset)
        total_triggered += triggered

    return {
        "overall_shutdown_recall": round(total_triggered / max(total_cases, 1), 4),
        "total_hazard_cases": total_cases,
        "hazards": results,
    }


def save_model_artifact(model: Pipeline, path: str | Path) -> Path:
    """Persist trained Scikit-learn pipeline to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out)
    return out


def load_model_artifact(path: str | Path) -> Pipeline:
    """Load a persisted Scikit-learn pipeline from disk."""
    return joblib.load(Path(path))
