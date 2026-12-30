"""Deterministic threshold-based fail-safe and safe-shutdown rule engine.

Designed to protect rotating machinery whenever sensor data are missing,
corrupted, overly noisy, frozen, or exceed hard physical safety ceilings — even
if the downstream ML classifier becomes uncertain or unreliable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

import numpy as np

from atmoguard.equipment.physics_simulator import SensorWindow


class SafetyStatus(str, Enum):
    """Operational safety states emitted by MotoGuard-AI."""

    NORMAL = "NORMAL"
    WARNING = "WARNING"
    FAULT_DETECTED = "FAULT_DETECTED"
    SAFE_SHUTDOWN_ALERT = "SAFE_SHUTDOWN_ALERT"


@dataclass(frozen=True)
class SafetyThresholds:
    """Physical and signal-integrity thresholds governing fail-safe alerts."""

    # Sensor completeness & validity
    max_missing_fraction: float = 0.10
    min_vib_std_g: float = 1e-3
    min_temp_std_c: float = 1e-4
    min_rpm_for_freeze_check: float = 300.0

    # Sensor noise / saturation / range bounds
    adc_saturation_g: float = 24.0
    max_saturation_fraction: float = 0.005
    min_valid_temp_c: float = -30.0
    max_valid_temp_c: float = 180.0
    max_temp_noise_std_c: float = 4.5
    max_noise_floor_ratio: float = 0.85  # High-freq broadband noise floor / RMS

    # Hard physical safety limits (ISO 20816-inspired danger ceiling & thermal runaway)
    critical_vib_rms_g: float = 6.5
    critical_vib_peak_g: float = 22.0
    critical_temp_c: float = 95.0
    critical_temp_slope_c_per_s: float = 0.80

    # ML confidence fallback thresholds
    min_ml_confidence: float = 0.65
    conservative_vib_rms_g: float = 3.2
    conservative_temp_c: float = 82.0


@dataclass
class SensorHealthReport:
    """Audit summary of raw vibration and temperature telemetry integrity."""

    vib_missing_fraction: float
    temp_missing_fraction: float
    vib_saturation_fraction: float
    vib_rms_g: float
    vib_peak_g: float
    temp_max_c: float
    temp_min_c: float
    temp_slope_c_per_s: float
    temp_std_c: float
    noise_floor_ratio: float
    is_healthy: bool
    triggered_rules: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


class FallbackRuleEngine:
    """Evaluates deterministic sensor-integrity and hard physical safety interlocks."""

    def __init__(self, thresholds: Optional[SafetyThresholds] = None) -> None:
        self.thresholds = thresholds or SafetyThresholds()

    def assess_sensor_health(self, window: SensorWindow) -> SensorHealthReport:
        """Inspect raw telemetry before trusting ML inference."""
        th = self.thresholds
        vib = np.asarray(window.vibration_g, dtype=np.float64)
        temp = np.asarray(window.temperature_c, dtype=np.float64)

        triggered_rules: List[str] = []
        reasons: List[str] = []

        # 1. Missing / non-finite readings check
        vib_finite = np.isfinite(vib)
        temp_finite = np.isfinite(temp)
        vib_missing = 1.0 - float(np.mean(vib_finite)) if len(vib) > 0 else 1.0
        temp_missing = 1.0 - float(np.mean(temp_finite)) if len(temp) > 0 else 1.0

        if len(vib) < 32 or vib_missing > th.max_missing_fraction:
            triggered_rules.append("MISSING_VIBRATION_DATA")
            reasons.append(
                f"Vibration missing/NaN fraction {vib_missing:.1%} exceeds limit {th.max_missing_fraction:.1%}."
            )
        if len(temp) < 4 or temp_missing > th.max_missing_fraction:
            triggered_rules.append("MISSING_TEMPERATURE_DATA")
            reasons.append(
                f"Temperature missing/NaN fraction {temp_missing:.1%} exceeds limit {th.max_missing_fraction:.1%}."
            )

        vib_valid = vib[vib_finite]
        temp_valid = temp[temp_finite]

        if len(vib_valid) == 0 or len(temp_valid) == 0:
            return SensorHealthReport(
                vib_missing_fraction=vib_missing,
                temp_missing_fraction=temp_missing,
                vib_saturation_fraction=1.0,
                vib_rms_g=float("nan"),
                vib_peak_g=float("nan"),
                temp_max_c=float("nan"),
                temp_min_c=float("nan"),
                temp_slope_c_per_s=float("nan"),
                temp_std_c=float("nan"),
                noise_floor_ratio=1.0,
                is_healthy=False,
                triggered_rules=triggered_rules,
                reasons=reasons,
            )

        vib_ac = vib_valid - float(np.mean(vib_valid))
        vib_std = float(np.std(vib_ac))
        vib_rms = float(np.sqrt(np.mean(vib_ac ** 2)))
        vib_peak = float(np.max(np.abs(vib_ac)))
        sat_frac = float(np.mean(np.abs(vib_valid) >= th.adc_saturation_g))

        temp_max = float(np.max(temp_valid))
        temp_min = float(np.min(temp_valid))
        temp_std = float(np.std(temp_valid))
        # Compute linear temperature slope over finite indices
        t_idx = np.arange(len(temp), dtype=np.float64)[temp_finite] / max(window.temp_fs_hz, 1e-6)
        if len(t_idx) >= 2:
            tc = t_idx - np.mean(t_idx)
            temp_slope = float(
                np.sum(tc * (temp_valid - np.mean(temp_valid))) / (np.sum(tc ** 2) + 1e-9)
            )
        else:
            temp_slope = 0.0

        # Estimate broadband white-noise floor via median spectral flatness above 650 Hz
        noise_floor_ratio = self._estimate_noise_floor_ratio(vib_ac, window.vib_fs_hz)

        # 2. Frozen / flatlined sensor detection
        if window.rpm >= th.min_rpm_for_freeze_check and vib_std < th.min_vib_std_g:
            triggered_rules.append("FROZEN_VIBRATION_SENSOR")
            reasons.append(
                f"Vibration sensor appears frozen (std={vib_std:.2e} g at {window.rpm:.0f} RPM)."
            )
        if len(temp_valid) >= 8 and temp_std < th.min_temp_std_c:
            triggered_rules.append("FROZEN_TEMPERATURE_SENSOR")
            reasons.append(
                f"Temperature sensor appears stuck/flatlined (std={temp_std:.2e} C)."
            )

        # 3. Excessive sensor noise, saturation clipping, or out-of-range readings
        if sat_frac > th.max_saturation_fraction:
            triggered_rules.append("VIBRATION_SENSOR_SATURATION")
            reasons.append(
                f"Vibration ADC saturation/spikes in {sat_frac:.2%} of samples (>= {th.adc_saturation_g:.1f} g)."
            )
        if temp_min < th.min_valid_temp_c or temp_max > th.max_valid_temp_c:
            triggered_rules.append("TEMPERATURE_OUT_OF_RANGE")
            reasons.append(
                f"Temperature reading [{temp_min:.1f}, {temp_max:.1f}] C outside valid sensor range."
            )
        if temp_std > th.max_temp_noise_std_c and abs(temp_slope) < 2.0:
            triggered_rules.append("EXCESSIVE_TEMPERATURE_NOISE")
            reasons.append(
                f"Temperature channel jitter std={temp_std:.2f} C exceeds noise ceiling {th.max_temp_noise_std_c:.2f} C."
            )
        if noise_floor_ratio > th.max_noise_floor_ratio:
            triggered_rules.append("EXCESSIVE_VIBRATION_NOISE")
            reasons.append(
                f"Vibration broadband noise ratio ({noise_floor_ratio:.2f}) indicates severely degraded SNR."
            )

        # 4. Hard physical safety limits (independent of ML)
        if vib_rms >= th.critical_vib_rms_g or vib_peak >= th.critical_vib_peak_g:
            triggered_rules.append("CRITICAL_VIBRATION_LIMIT")
            reasons.append(
                f"Critical vibration exceeded (RMS={vib_rms:.2f} g, Peak={vib_peak:.2f} g)."
            )
        if temp_max >= th.critical_temp_c:
            triggered_rules.append("CRITICAL_TEMPERATURE_LIMIT")
            reasons.append(
                f"Housing temperature {temp_max:.1f} C reached critical limit {th.critical_temp_c:.1f} C."
            )
        if temp_slope >= th.critical_temp_slope_c_per_s:
            triggered_rules.append("THERMAL_RUNAWAY_RATE")
            reasons.append(
                f"Rapid thermal runaway detected (dT/dt={temp_slope:.2f} C/s >= {th.critical_temp_slope_c_per_s:.2f} C/s)."
            )

        return SensorHealthReport(
            vib_missing_fraction=vib_missing,
            temp_missing_fraction=temp_missing,
            vib_saturation_fraction=sat_frac,
            vib_rms_g=vib_rms,
            vib_peak_g=vib_peak,
            temp_max_c=temp_max,
            temp_min_c=temp_min,
            temp_slope_c_per_s=temp_slope,
            temp_std_c=temp_std,
            noise_floor_ratio=noise_floor_ratio,
            is_healthy=len(triggered_rules) == 0,
            triggered_rules=triggered_rules,
            reasons=reasons,
        )

    def evaluate_ml_fallback(
        self,
        health: SensorHealthReport,
        ml_label: str,
        ml_confidence: float,
    ) -> Dict[str, object]:
        """Resolve final safety status by fusing deterministic rules with ML confidence."""
        th = self.thresholds

        if not health.is_healthy:
            return {
                "status": SafetyStatus.SAFE_SHUTDOWN_ALERT,
                "fallback_triggered": True,
                "triggered_rules": list(health.triggered_rules),
                "reasons": list(health.reasons),
                "recommended_action": (
                    "IMMEDIATE SAFE SHUTDOWN: Sensor integrity fault or critical physical ceiling "
                    "tripped deterministic safety interlock."
                ),
            }

        # Low-confidence ML prediction fallback to conservative physical bounds
        if ml_confidence < th.min_ml_confidence:
            rules = ["LOW_ML_CONFIDENCE_FALLBACK"]
            reasons = [
                f"ML classifier confidence ({ml_confidence:.1%}) below threshold ({th.min_ml_confidence:.1%})."
            ]
            if (
                health.vib_rms_g >= th.conservative_vib_rms_g
                or health.temp_max_c >= th.conservative_temp_c
            ):
                rules.append("CONSERVATIVE_THRESHOLD_BREACH")
                reasons.append(
                    f"Conservative fallback threshold breached (RMS={health.vib_rms_g:.2f} g, "
                    f"T_max={health.temp_max_c:.1f} C) under uncertain ML prediction."
                )
                return {
                    "status": SafetyStatus.SAFE_SHUTDOWN_ALERT,
                    "fallback_triggered": True,
                    "triggered_rules": rules,
                    "reasons": reasons,
                    "recommended_action": (
                        "SAFE SHUTDOWN ALERT: Uncertain ML inference coupled with elevated "
                        "vibration/temperature exceeded conservative threshold."
                    ),
                }
            return {
                "status": SafetyStatus.WARNING,
                "fallback_triggered": True,
                "triggered_rules": rules,
                "reasons": reasons,
                "recommended_action": (
                    "INSPECT SENSOR & EQUIPMENT: Classifier confidence low; operating within "
                    "conservative physical bounds but manual verification required."
                ),
            }

        if ml_label == "normal":
            return {
                "status": SafetyStatus.NORMAL,
                "fallback_triggered": False,
                "triggered_rules": [],
                "reasons": ["Telemetry healthy and ML classifies nominal operation."],
                "recommended_action": "Continue normal operation.",
            }

        return {
            "status": SafetyStatus.FAULT_DETECTED,
            "fallback_triggered": False,
            "triggered_rules": [],
            "reasons": [
                f"Early mechanical fault '{ml_label}' identified with {ml_confidence:.1%} confidence."
            ],
            "recommended_action": (
                f"Schedule preventive maintenance for '{ml_label}'; monitor vibration & thermal trend."
            ),
        }

    @staticmethod
    def _estimate_noise_floor_ratio(vib_ac: np.ndarray, fs: float) -> float:
        """Estimate broadband white-noise fraction using upper-spectrum flatness.

        When an accelerometer channel is overwhelmed by white noise (very low SNR),
        spectral energy spreads uniformly across the high-frequency Nyquist tail
        (750 Hz .. Nyquist) with spectral flatness approaching 1.0.
        """
        n = len(vib_ac)
        if n < 64 or float(np.std(vib_ac)) < 1e-8:
            return 0.0
        spec = np.abs(np.fft.rfft(vib_ac * np.hanning(n))) ** 2
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        total = float(np.sum(spec[1:])) + 1e-12
        hf_mask = freqs >= 750.0
        if not np.any(hf_mask):
            return 0.0
        hf_spec = spec[hf_mask] + 1e-12
        # Extrapolate expected full-band white noise power from upper-band median PSD
        median_psd = float(np.median(hf_spec))
        est_white_power = (median_psd / np.log(2.0)) * len(spec[1:])
        return float(np.clip(est_white_power / total, 0.0, 1.0))
