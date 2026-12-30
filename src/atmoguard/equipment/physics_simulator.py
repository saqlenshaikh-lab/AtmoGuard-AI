"""Coupled vibro-thermal physics simulator for rotating industrial equipment.

Models a 3-phase rotating shaft/bearing assembly under normal operation and five
early-to-moderate mechanical fault modes:
  1. normal                   : Nominal residual unbalance + thermal equilibrium.
  2. rotor_unbalance          : Mass eccentricity centrifugal force F = m * e * omega^2
                                driving synchronous 1x shaft-speed vibration.
  3. shaft_misalignment       : Angular/parallel coupling offset exciting dominant
                                2x and 3x shaft harmonics plus phase coupling.
  4. bearing_wear             : Localized outer-race spall exciting periodic damped
                                structural resonance impulses at BPFO ~ 3.58 * f_r.
  5. mechanical_looseness     : Structural pedestal clearance nonlinearity producing
                                0.5x / 1.5x subharmonics, rich harmonic comb, and
                                asymmetric impact truncation.
  6. lubrication_degradation  : Boundary-layer friction increase driving broadband
                                high-frequency friction noise and elevated thermal
                                dissipation governed by a lumped-capacitance ODE:
                                  C_th * dT/dt = P_loss(L, omega, mu) - (T - T_amb) / R_th.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


FAULT_CLASSES: Tuple[str, ...] = (
    "normal",
    "rotor_unbalance",
    "shaft_misalignment",
    "bearing_wear",
    "mechanical_looseness",
    "lubrication_degradation",
)


@dataclass(frozen=True)
class SimulationConfig:
    """Sampling and physical parameters for the rotating machinery model."""

    vib_fs_hz: float = 2048.0
    temp_fs_hz: float = 32.0
    duration_s: float = 1.0
    # 9-ball deep-groove bearing geometry: BPFO = (n/2) * f_r * (1 - (d/D)*cos(alpha))
    bearing_n_balls: int = 9
    bearing_ball_to_pitch_ratio: float = 0.205
    # Lumped-capacitance thermal parameters for motor bearing housing
    thermal_resistance_c_per_w: float = 0.14
    thermal_capacitance_j_per_c: float = 180.0

    @property
    def bpfo_order(self) -> float:
        """Ball-pass frequency outer race as a multiple of shaft rotation frequency."""
        return 0.5 * self.bearing_n_balls * (1.0 - self.bearing_ball_to_pitch_ratio)


@dataclass
class SensorWindow:
    """Single synchronized telemetry window of vibration and temperature readings."""

    vibration_g: np.ndarray
    temperature_c: np.ndarray
    rpm: float
    load_factor: float
    ambient_temp_c: float
    vib_fs_hz: float = 2048.0
    temp_fs_hz: float = 32.0
    label: Optional[str] = None
    severity: float = 0.0
    snr_db: Optional[float] = None
    metadata: Optional[Dict[str, float | str]] = None


def _inject_noise_at_snr(
    signal: np.ndarray,
    target_snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add white Gaussian sensor noise calibrated to a target SNR (in dB)."""
    signal_power = float(np.mean(signal ** 2))
    if signal_power <= 1e-12:
        noise_std = 0.12
    else:
        noise_power = signal_power / (10.0 ** (target_snr_db / 10.0))
        noise_std = float(np.sqrt(max(noise_power, 1e-10)))
    return signal + rng.normal(0.0, noise_std, size=signal.shape)


def _bearing_impulse_train(
    t: np.ndarray,
    f_shaft: float,
    bpfo_order: float,
    severity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate periodic bearing spall impacts exciting damped housing resonance."""
    f_bpfo = bpfo_order * f_shaft
    period = 1.0 / max(f_bpfo, 1.0)
    f_res = rng.uniform(520.0, 760.0)
    # Higher damping produces crisp, isolated impact bursts between ball passes
    zeta = rng.uniform(0.11, 0.17)
    omega_n = 2.0 * np.pi * f_res
    omega_d = omega_n * np.sqrt(max(1.0 - zeta ** 2, 1e-4))

    signal = np.zeros_like(t)
    t_impact = rng.uniform(0.0, period)
    # Slight random slip jitter (1-2%) is physically characteristic of rolling elements
    amp_base = (1.5 + 3.2 * severity) * rng.uniform(0.82, 1.18)
    while t_impact < t[-1]:
        dt = t - t_impact
        mask = (dt >= 0.0) & (dt < 0.025)
        if np.any(mask):
            dt_m = dt[mask]
            # Load-zone modulation concentrates impacts inside the radial load arc
            load_mod = (0.5 + 0.5 * np.cos(2.0 * np.pi * f_shaft * t_impact)) ** 1.6
            impulse = (
                amp_base
                * (0.18 + 0.82 * load_mod)
                * rng.uniform(0.80, 1.25)
                * np.exp(-zeta * omega_n * dt_m)
                * np.sin(omega_d * dt_m)
            )
            signal[mask] += impulse
        t_impact += period * rng.uniform(0.985, 1.015)
    return signal


def _bandlimited_friction_noise(
    n_samples: int,
    fs: float,
    low_hz: float,
    high_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize band-limited stochastic friction hiss via frequency-domain shaping."""
    white = rng.normal(0.0, 1.0, size=n_samples)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / fs)
    # Smooth cosine-tapered passband for realistic broadband sliding contact noise
    passband = np.where((freqs >= low_hz) & (freqs <= high_hz), 1.0, 0.0)
    filtered = np.fft.irfft(spectrum * passband, n=n_samples)
    std = float(np.std(filtered))
    return filtered / max(std, 1e-8)


def _simulate_temperature_trace(
    t_temp: np.ndarray,
    fault_type: str,
    severity: float,
    rpm: float,
    load_factor: float,
    ambient_temp_c: float,
    config: SimulationConfig,
    rng: np.random.Generator,
    temp_noise_std: float = 0.18,
) -> np.ndarray:
    """Simulate housing temperature via lumped-capacitance thermal balance ODE.

    C_th * dT/dt = P_loss - (T - T_amb) / R_th
    """
    omega_ratio = rpm / 1800.0
    # Realistic unit-to-unit manufacturing tolerance & ambient calibration bias
    base_power_w = (115.0 + 95.0 * (load_factor ** 1.6)) * (0.75 + 0.25 * omega_ratio)
    base_power_w *= rng.uniform(0.84, 1.16)

    # Extra frictional heat generation and transient heating rate per fault mechanism
    extra_power_map = {
        "normal": 0.0,
        "rotor_unbalance": 28.0 * severity * (omega_ratio ** 1.4),
        "shaft_misalignment": 52.0 * severity * (0.6 + 0.4 * load_factor),
        "bearing_wear": 62.0 * severity * (0.7 + 0.3 * omega_ratio),
        "mechanical_looseness": 34.0 * severity,
        "lubrication_degradation": (110.0 + 115.0 * severity) * (0.65 + 0.35 * omega_ratio),
    }
    extra_power_w = extra_power_map[fault_type] * rng.uniform(0.82, 1.18)
    t_eq = (
        ambient_temp_c
        + rng.normal(0.0, 1.6)
        + (base_power_w + extra_power_w) * config.thermal_resistance_c_per_w
    )

    # Initial offset below/near equilibrium to capture transient heating physics
    if fault_type == "lubrication_degradation":
        # Active thermal ramp under depleted lubrication film
        t0 = t_eq - rng.uniform(1.5, 4.5) * (0.6 + severity)
        tau = config.thermal_resistance_c_per_w * config.thermal_capacitance_j_per_c * 0.25
        # Add sustained frictional drift rate (C/s) during incipient seizure
        ramp = rng.uniform(0.10, 0.32) * (0.5 + severity) * t_temp
        trace = t_eq + (t0 - t_eq) * np.exp(-t_temp / max(tau, 1.0)) + ramp
    elif fault_type in ("bearing_wear", "shaft_misalignment"):
        t0 = t_eq - rng.uniform(0.4, 1.8) * severity
        tau = config.thermal_resistance_c_per_w * config.thermal_capacitance_j_per_c * 0.45
        trace = t_eq + (t0 - t_eq) * np.exp(-t_temp / max(tau, 1.0))
    else:
        t0 = t_eq + rng.uniform(-0.4, 0.4)
        tau = config.thermal_resistance_c_per_w * config.thermal_capacitance_j_per_c
        trace = t_eq + (t0 - t_eq) * np.exp(-t_temp / max(tau, 1.0))

    trace += rng.normal(0.0, temp_noise_std, size=t_temp.shape)
    return trace


def simulate_sensor_window(
    fault_type: str,
    rng: np.random.Generator,
    severity: Optional[float] = None,
    rpm: Optional[float] = None,
    load_factor: Optional[float] = None,
    ambient_temp_c: Optional[float] = None,
    snr_db: Optional[float] = None,
    temp_noise_std: float = 0.18,
    config: Optional[SimulationConfig] = None,
) -> SensorWindow:
    """Generate one physics-informed vibration + temperature telemetry window."""
    if fault_type not in FAULT_CLASSES:
        raise ValueError(f"Unknown fault_type '{fault_type}'. Must be one of {FAULT_CLASSES}.")

    cfg = config or SimulationConfig()
    rpm = float(rpm if rpm is not None else rng.uniform(1200.0, 3600.0))
    load_factor = float(load_factor if load_factor is not None else rng.uniform(0.45, 1.05))
    ambient_temp_c = float(
        ambient_temp_c if ambient_temp_c is not None else rng.uniform(18.0, 34.0)
    )
    if severity is None:
        severity = 0.0 if fault_type == "normal" else float(rng.uniform(0.25, 0.95))
    if snr_db is None:
        snr_db = float(rng.uniform(9.0, 18.0))

    n_vib = int(round(cfg.vib_fs_hz * cfg.duration_s))
    n_temp = int(round(cfg.temp_fs_hz * cfg.duration_s))
    t_vib = np.arange(n_vib, dtype=np.float64) / cfg.vib_fs_hz
    t_temp = np.arange(n_temp, dtype=np.float64) / cfg.temp_fs_hz

    f_shaft = (rpm / 60.0) * rng.uniform(0.985, 1.015)  # Minor induction slip / tachometer tolerance
    speed_scale = (f_shaft / 30.0) ** 2  # Centrifugal force scaling ~ omega^2
    phases = rng.uniform(0.0, 2.0 * np.pi, size=8)

    # Healthy background vibration with realistic unit-to-unit structural variance & minor harmonics
    vib = (
        rng.uniform(0.24, 0.82) * np.sin(2.0 * np.pi * f_shaft * t_vib + phases[0])
        + rng.uniform(0.08, 0.34) * np.sin(2.0 * np.pi * 2.0 * f_shaft * t_vib + phases[1])
        + rng.uniform(0.04, 0.20) * np.sin(2.0 * np.pi * 3.0 * f_shaft * t_vib + phases[2])
        + rng.uniform(0.02, 0.14) * np.sin(2.0 * np.pi * 0.5 * f_shaft * t_vib + phases[4])
        + rng.uniform(0.04, 0.15)
        * np.sin(2.0 * np.pi * rng.uniform(180.0, 290.0) * t_vib + phases[3])
        + rng.uniform(0.08, 0.28) * _bandlimited_friction_noise(n_vib, cfg.vib_fs_hz, 240.0, 760.0, rng)
    )

    if fault_type == "rotor_unbalance":
        # Strong synchronous 1x amplitude scaling with omega^2 and eccentricity severity
        a1 = (0.28 + 1.55 * severity) * (0.55 + 0.45 * np.clip(speed_scale, 0.4, 2.2))
        vib += a1 * np.sin(2.0 * np.pi * f_shaft * t_vib + phases[0])
        vib += (0.06 + 0.26 * severity) * np.sin(2.0 * np.pi * 2.0 * f_shaft * t_vib + phases[1])

    elif fault_type == "shaft_misalignment":
        # Dominant 2x harmonic with strong 3x harmonic and mild 1x coupling
        a2 = (0.30 + 1.45 * severity) * (0.75 + 0.25 * load_factor)
        a3 = (0.14 + 0.62 * severity) * (0.75 + 0.25 * load_factor)
        a1 = 0.20 + 0.52 * severity
        vib += (
            a1 * np.sin(2.0 * np.pi * f_shaft * t_vib + phases[0])
            + a2 * np.sin(2.0 * np.pi * 2.0 * f_shaft * t_vib + phases[1])
            + a3 * np.sin(2.0 * np.pi * 3.0 * f_shaft * t_vib + phases[2])
        )

    elif fault_type == "bearing_wear":
        vib += _bearing_impulse_train(t_vib, f_shaft, cfg.bpfo_order, severity, rng)
        # Subtle increase in broadband high-frequency noise floor
        vib += (0.08 + 0.28 * severity) * _bandlimited_friction_noise(
            n_vib, cfg.vib_fs_hz, 360.0, 820.0, rng
        )

    elif fault_type == "mechanical_looseness":
        # Half-order subharmonics (0.5x, 1.5x) + rich harmonic comb (1x..6x) + asymmetric clipping
        sub_amp = 0.14 + 0.78 * severity
        vib += (
            sub_amp * np.sin(2.0 * np.pi * 0.5 * f_shaft * t_vib + phases[4])
            + (0.12 + 0.54 * severity) * np.sin(2.0 * np.pi * 1.5 * f_shaft * t_vib + phases[5])
        )
        for k in range(1, 7):
            harm_amp = (0.16 + 0.50 * severity) / (k ** 0.55)
            vib += harm_amp * np.sin(2.0 * np.pi * k * f_shaft * t_vib + phases[k % 8])
        # Mechanical pedestal impact asymmetry (soft one-sided clipping)
        clip_level = max(0.95, 2.2 - 0.8 * severity)
        vib = np.where(vib > clip_level, clip_level + 0.35 * (vib - clip_level), vib)

    elif fault_type == "lubrication_degradation":
        # Broadband high-frequency sliding friction noise + slight 1x/2x drag
        friction_amp = 0.22 + 0.98 * severity
        vib += friction_amp * _bandlimited_friction_noise(
            n_vib, cfg.vib_fs_hz, 240.0, 780.0, rng
        )
        vib += (0.12 + 0.25 * severity) * np.sin(2.0 * np.pi * f_shaft * t_vib + phases[0])

    # Inject calibrated broadband measurement noise
    vib_noisy = _inject_noise_at_snr(vib, target_snr_db=snr_db, rng=rng)

    temp_trace = _simulate_temperature_trace(
        t_temp=t_temp,
        fault_type=fault_type,
        severity=severity,
        rpm=rpm,
        load_factor=load_factor,
        ambient_temp_c=ambient_temp_c,
        config=cfg,
        rng=rng,
        temp_noise_std=temp_noise_std,
    )

    return SensorWindow(
        vibration_g=vib_noisy,
        temperature_c=temp_trace,
        rpm=rpm,
        load_factor=load_factor,
        ambient_temp_c=ambient_temp_c,
        vib_fs_hz=cfg.vib_fs_hz,
        temp_fs_hz=cfg.temp_fs_hz,
        label=fault_type,
        severity=severity,
        snr_db=snr_db,
    )


def apply_sensor_corruption(
    window: SensorWindow,
    rng: np.random.Generator,
    dropout_fraction: float = 0.0,
    spike_count: int = 0,
    extra_noise_std: float = 0.0,
    freeze_vibration: bool = False,
    freeze_temperature: bool = False,
    temp_offset_c: float = 0.0,
) -> SensorWindow:
    """Return a corrupted copy of a telemetry window for stress & fail-safe testing."""
    vib = window.vibration_g.copy()
    temp = window.temperature_c.copy() + temp_offset_c

    if extra_noise_std > 0.0:
        vib += rng.normal(0.0, extra_noise_std, size=vib.shape)

    if spike_count > 0:
        idx = rng.choice(len(vib), size=min(spike_count, len(vib)), replace=False)
        signs = rng.choice([-1.0, 1.0], size=len(idx))
        vib[idx] = signs * rng.uniform(26.0, 35.0, size=len(idx))

    if dropout_fraction > 0.0:
        n_drop_vib = int(round(dropout_fraction * len(vib)))
        if n_drop_vib > 0:
            drop_idx = rng.choice(len(vib), size=min(n_drop_vib, len(vib)), replace=False)
            vib[drop_idx] = np.nan
        n_drop_temp = int(round(dropout_fraction * len(temp)))
        if n_drop_temp > 0:
            drop_idx_t = rng.choice(len(temp), size=min(n_drop_temp, len(temp)), replace=False)
            temp[drop_idx_t] = np.nan

    if freeze_vibration:
        vib[:] = float(np.nanmean(vib)) if np.any(np.isfinite(vib)) else 0.0

    if freeze_temperature:
        temp[:] = float(np.nanmean(temp)) if np.any(np.isfinite(temp)) else 45.0

    return SensorWindow(
        vibration_g=vib,
        temperature_c=temp,
        rpm=window.rpm,
        load_factor=window.load_factor,
        ambient_temp_c=window.ambient_temp_c,
        vib_fs_hz=window.vib_fs_hz,
        temp_fs_hz=window.temp_fs_hz,
        label=window.label,
        severity=window.severity,
        snr_db=window.snr_db,
        metadata={"corrupted": "true"},
    )


def generate_labeled_dataset(
    samples_per_class: int = 350,
    seed: int = 42,
    severity_range: Tuple[float, float] = (0.12, 0.92),
    snr_db_range: Tuple[float, float] = (5.5, 17.5),
    rpm_range: Tuple[float, float] = (1200.0, 3600.0),
    ambient_range: Tuple[float, float] = (18.0, 34.0),
    temp_noise_std: float | Tuple[float, float] = (0.12, 0.50),
    config: Optional[SimulationConfig] = None,
) -> List[SensorWindow]:
    """Generate a balanced list of physics-simulated telemetry windows."""
    rng = np.random.default_rng(seed)
    cfg = config or SimulationConfig()
    windows: List[SensorWindow] = []

    for fault in FAULT_CLASSES:
        for _ in range(samples_per_class):
            sev = 0.0 if fault == "normal" else float(rng.uniform(*severity_range))
            t_noise = (
                float(rng.uniform(*temp_noise_std))
                if isinstance(temp_noise_std, tuple)
                else float(temp_noise_std)
            )
            win = simulate_sensor_window(
                fault_type=fault,
                rng=rng,
                severity=sev,
                rpm=float(rng.uniform(*rpm_range)),
                load_factor=float(rng.uniform(0.45, 1.05)),
                ambient_temp_c=float(rng.uniform(*ambient_range)),
                snr_db=float(rng.uniform(*snr_db_range)),
                temp_noise_std=t_noise,
                config=cfg,
            )
            windows.append(win)

    order = rng.permutation(len(windows))
    return [windows[i] for i in order]
