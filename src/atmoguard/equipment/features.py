"""Time-domain, FFT spectral, Hilbert-envelope, and thermal feature extraction."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import kurtosis, skew

from atmoguard.equipment.physics_simulator import SensorWindow


FEATURE_COLUMNS: List[str] = [
    # Time-domain vibration diagnostics
    "vib_rms",
    "vib_peak",
    "vib_peak_to_peak",
    "vib_crest_factor",
    "vib_kurtosis",
    "vib_skewness",
    "vib_impulse_factor",
    "vib_clearance_factor",
    "vib_zero_crossing_rate",
    # Frequency-domain & shaft-order spectral physics
    "spec_centroid_hz",
    "spec_bandwidth_hz",
    "spec_entropy",
    "dominant_freq_hz",
    "dominant_order",
    "harmonic_1x_frac",
    "harmonic_2x_frac",
    "harmonic_3x_frac",
    "subharmonic_frac",
    "ratio_2x_1x",
    "band_low_frac",
    "band_mid_frac",
    "band_high_frac",
    # High-frequency Hilbert envelope (bearing impulse signature)
    "envelope_kurtosis",
    "envelope_rms",
    # Thermal & operating state
    "temp_mean_c",
    "temp_max_c",
    "temp_excess_c",
    "temp_slope_c_per_s",
    "temp_std_c",
    "rpm",
    "load_factor",
]


def _clean_interpolate_1d(arr: np.ndarray) -> np.ndarray:
    """Linearly interpolate isolated NaN/Inf points for recoverable telemetry."""
    out = np.asarray(arr, dtype=np.float64).copy()
    finite_mask = np.isfinite(out)
    if np.all(finite_mask):
        return out
    if not np.any(finite_mask):
        return np.zeros_like(out)
    idx = np.arange(len(out))
    out[~finite_mask] = np.interp(idx[~finite_mask], idx[finite_mask], out[finite_mask])
    return out


def _narrowband_power(
    freqs: np.ndarray,
    psd: np.ndarray,
    center_hz: float,
    half_width_hz: float = 3.5,
) -> float:
    """Integrate spectral power in a narrow frequency band around a target harmonic."""
    mask = (freqs >= max(0.5, center_hz - half_width_hz)) & (freqs <= center_hz + half_width_hz)
    if not np.any(mask):
        return 0.0
    return float(np.sum(psd[mask]))


def _compute_highfreq_envelope(vib: np.ndarray, fs: float) -> np.ndarray:
    """Bandpass-filter housing resonance region (300-850 Hz) and extract Hilbert envelope."""
    nyq = 0.5 * fs
    low = min(300.0 / nyq, 0.90)
    high = min(850.0 / nyq, 0.98)
    if len(vib) < 32 or low >= high:
        return np.abs(vib)
    b, a = butter(3, [low, high], btype="bandpass")
    filtered = filtfilt(b, a, vib)
    analytic = hilbert(filtered)
    return np.abs(analytic)


def extract_features(window: SensorWindow) -> Dict[str, float]:
    """Extract physics-informed vibration, spectral, envelope, and thermal features."""
    vib = _clean_interpolate_1d(window.vibration_g)
    temp = _clean_interpolate_1d(window.temperature_c)

    # Remove DC offset from accelerometer signal
    vib_ac = vib - float(np.mean(vib))
    abs_vib = np.abs(vib_ac)
    eps = 1e-9

    vib_rms = float(np.sqrt(np.mean(vib_ac ** 2)))
    vib_peak = float(np.max(abs_vib))
    vib_p2p = float(np.max(vib_ac) - np.min(vib_ac))
    mean_abs = float(np.mean(abs_vib))
    sqrt_mean = float(np.mean(np.sqrt(abs_vib + eps)) ** 2)

    crest_factor = vib_peak / max(vib_rms, eps)
    impulse_factor = vib_peak / max(mean_abs, eps)
    clearance_factor = vib_peak / max(sqrt_mean, eps)
    vib_kurt = float(kurtosis(vib_ac, fisher=True, bias=False)) if vib_rms > 1e-7 else 0.0
    vib_skew = float(skew(vib_ac, bias=False)) if vib_rms > 1e-7 else 0.0
    zcr = float(np.mean(np.diff(np.signbit(vib_ac))))

    # Hann-windowed one-sided power spectrum
    n = len(vib_ac)
    hann = np.hanning(n)
    spec = np.fft.rfft(vib_ac * hann)
    freqs = np.fft.rfftfreq(n, d=1.0 / window.vib_fs_hz)
    psd = (np.abs(spec) ** 2) / max(float(np.sum(hann ** 2)), eps)
    # Ignore DC bin for spectral moments
    psd_ac = psd[1:]
    freqs_ac = freqs[1:]
    total_power = float(np.sum(psd_ac)) + eps
    prob = psd_ac / total_power

    spec_centroid = float(np.sum(freqs_ac * prob))
    spec_bandwidth = float(np.sqrt(np.sum(((freqs_ac - spec_centroid) ** 2) * prob)))
    spec_entropy = float(-np.sum(prob * np.log2(prob + 1e-12)) / np.log2(len(prob)))

    dom_idx = int(np.argmax(psd_ac))
    dominant_freq = float(freqs_ac[dom_idx])
    f_shaft = max(window.rpm / 60.0, 1.0)
    dominant_order = dominant_freq / f_shaft

    # Shaft-order harmonic energy fractions
    bw = max(2.5, 0.08 * f_shaft)
    p_1x = _narrowband_power(freqs_ac, psd_ac, 1.0 * f_shaft, bw)
    p_2x = _narrowband_power(freqs_ac, psd_ac, 2.0 * f_shaft, bw)
    p_3x = _narrowband_power(freqs_ac, psd_ac, 3.0 * f_shaft, bw)
    p_sub = _narrowband_power(freqs_ac, psd_ac, 0.5 * f_shaft, bw) + _narrowband_power(
        freqs_ac, psd_ac, 1.5 * f_shaft, bw
    )

    harmonic_1x_frac = p_1x / total_power
    harmonic_2x_frac = p_2x / total_power
    harmonic_3x_frac = p_3x / total_power
    subharmonic_frac = p_sub / total_power
    ratio_2x_1x = p_2x / (p_1x + 1e-6)

    # Broad frequency energy distribution
    band_low = float(np.sum(psd_ac[freqs_ac < 140.0])) / total_power
    band_mid = float(np.sum(psd_ac[(freqs_ac >= 140.0) & (freqs_ac < 350.0)])) / total_power
    band_high = float(np.sum(psd_ac[freqs_ac >= 350.0])) / total_power

    # High-frequency envelope statistics for bearing defect impulses
    envelope = _compute_highfreq_envelope(vib_ac, window.vib_fs_hz)
    env_ac = envelope - float(np.mean(envelope))
    env_rms = float(np.sqrt(np.mean(envelope ** 2)))
    env_kurt = float(kurtosis(env_ac, fisher=True, bias=False)) if np.std(env_ac) > 1e-7 else 0.0

    # Thermal statistics and linear heating rate dT/dt
    t_temp = np.arange(len(temp), dtype=np.float64) / max(window.temp_fs_hz, 1e-6)
    temp_mean = float(np.mean(temp))
    temp_max = float(np.max(temp))
    temp_excess = temp_mean - float(window.ambient_temp_c)
    temp_std = float(np.std(temp))
    if len(temp) >= 2:
        t_centered = t_temp - np.mean(t_temp)
        denom = float(np.sum(t_centered ** 2)) + eps
        temp_slope = float(np.sum(t_centered * (temp - temp_mean)) / denom)
    else:
        temp_slope = 0.0

    return {
        "vib_rms": vib_rms,
        "vib_peak": vib_peak,
        "vib_peak_to_peak": vib_p2p,
        "vib_crest_factor": crest_factor,
        "vib_kurtosis": vib_kurt,
        "vib_skewness": vib_skew,
        "vib_impulse_factor": impulse_factor,
        "vib_clearance_factor": clearance_factor,
        "vib_zero_crossing_rate": zcr,
        "spec_centroid_hz": spec_centroid,
        "spec_bandwidth_hz": spec_bandwidth,
        "spec_entropy": spec_entropy,
        "dominant_freq_hz": dominant_freq,
        "dominant_order": dominant_order,
        "harmonic_1x_frac": harmonic_1x_frac,
        "harmonic_2x_frac": harmonic_2x_frac,
        "harmonic_3x_frac": harmonic_3x_frac,
        "subharmonic_frac": subharmonic_frac,
        "ratio_2x_1x": ratio_2x_1x,
        "band_low_frac": band_low,
        "band_mid_frac": band_mid,
        "band_high_frac": band_high,
        "envelope_kurtosis": env_kurt,
        "envelope_rms": env_rms,
        "temp_mean_c": temp_mean,
        "temp_max_c": temp_max,
        "temp_excess_c": temp_excess,
        "temp_slope_c_per_s": temp_slope,
        "temp_std_c": temp_std,
        "rpm": float(window.rpm),
        "load_factor": float(window.load_factor),
    }


def extract_features_batch(
    windows: Sequence[SensorWindow],
    include_label: bool = True,
) -> pd.DataFrame:
    """Convert a sequence of SensorWindow objects into a tidy feature DataFrame."""
    rows = [extract_features(w) for w in windows]
    df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    if include_label and windows and windows[0].label is not None:
        df["label"] = [w.label for w in windows]
        df["severity"] = [w.severity for w in windows]
        df["snr_db"] = [w.snr_db if w.snr_db is not None else np.nan for w in windows]
    return df
