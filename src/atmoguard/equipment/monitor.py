"""Unified MotoGuard-AI runtime monitor combining ML inference with fail-safe rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from atmoguard.equipment.fallback import (
    FallbackRuleEngine,
    SafetyStatus,
    SafetyThresholds,
    SensorHealthReport,
)
from atmoguard.equipment.features import FEATURE_COLUMNS, extract_features
from atmoguard.equipment.physics_simulator import SensorWindow


@dataclass
class DiagnosticDecision:
    """Structured real-time diagnostic and safety output for a telemetry window."""

    status: SafetyStatus
    predicted_fault: str
    ml_confidence: float
    class_probabilities: Dict[str, float]
    fallback_triggered: bool
    triggered_rules: List[str]
    reasons: List[str]
    recommended_action: str
    sensor_health: SensorHealthReport
    key_telemetry: Dict[str, float]


class MotoGuardMonitor:
    """Production-style fault monitor pairing Scikit-learn classification with fail-safe interlocks."""

    def __init__(
        self,
        model: Pipeline,
        thresholds: Optional[SafetyThresholds] = None,
    ) -> None:
        self.model = model
        self.fallback_engine = FallbackRuleEngine(thresholds=thresholds)

    def diagnose(self, window: SensorWindow) -> DiagnosticDecision:
        """Evaluate a vibration + temperature window and return a safety-validated decision."""
        health = self.fallback_engine.assess_sensor_health(window)

        # If telemetry is completely missing, bypass ML and trip safe shutdown immediately
        if (
            health.vib_missing_fraction > self.fallback_engine.thresholds.max_missing_fraction
            or health.temp_missing_fraction > self.fallback_engine.thresholds.max_missing_fraction
        ):
            resolved = self.fallback_engine.evaluate_ml_fallback(
                health=health,
                ml_label="unknown",
                ml_confidence=0.0,
            )
            return DiagnosticDecision(
                status=resolved["status"],
                predicted_fault="unreliable_sensor_input",
                ml_confidence=0.0,
                class_probabilities={},
                fallback_triggered=True,
                triggered_rules=list(resolved["triggered_rules"]),
                reasons=list(resolved["reasons"]),
                recommended_action=str(resolved["recommended_action"]),
                sensor_health=health,
                key_telemetry={
                    "rpm": float(window.rpm),
                    "vib_rms_g": health.vib_rms_g,
                    "temp_max_c": health.temp_max_c,
                    "temp_slope_c_per_s": health.temp_slope_c_per_s,
                },
            )

        feat_dict = extract_features(window)
        X_row = pd.DataFrame([feat_dict], columns=FEATURE_COLUMNS)
        probs = self.model.predict_proba(X_row)[0]
        classes = [str(c) for c in self.model.classes_]
        prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}

        best_idx = int(np.argmax(probs))
        ml_label = classes[best_idx]
        ml_conf = float(probs[best_idx])

        resolved = self.fallback_engine.evaluate_ml_fallback(
            health=health,
            ml_label=ml_label,
            ml_confidence=ml_conf,
        )

        return DiagnosticDecision(
            status=resolved["status"],
            predicted_fault=ml_label if health.is_healthy else "sensor_or_limit_override",
            ml_confidence=round(ml_conf, 4),
            class_probabilities=prob_map,
            fallback_triggered=bool(resolved["fallback_triggered"]),
            triggered_rules=list(resolved["triggered_rules"]),
            reasons=list(resolved["reasons"]),
            recommended_action=str(resolved["recommended_action"]),
            sensor_health=health,
            key_telemetry={
                "rpm": float(window.rpm),
                "vib_rms_g": round(feat_dict["vib_rms"], 3),
                "vib_kurtosis": round(feat_dict["vib_kurtosis"], 3),
                "ratio_2x_1x": round(feat_dict["ratio_2x_1x"], 3),
                "temp_mean_c": round(feat_dict["temp_mean_c"], 2),
                "temp_slope_c_per_s": round(feat_dict["temp_slope_c_per_s"], 3),
            },
        )
