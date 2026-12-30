"""Official US EPA piecewise-linear Air Quality Index (AQI) calculations.

Implements 40 CFR Part 58 Appendix G sub-index linear interpolation across the
six criteria pollutants (including the updated 2024 US EPA PM2.5 breakpoints):
  I_p = ((I_Hi - I_Lo) / (BP_Hi - BP_Lo)) * (C_p - BP_Lo) + I_Lo
Composite AQI = max_p I_p, with dominant pollutant argmax_p I_p.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# Breakpoint tuples: (C_low, C_high, I_low, I_high)
# Units: PM2.5 (ug/m3, 24h), PM10 (ug/m3, 24h), O3 (ppb, 8h),
#        NO2 (ppb, 1h), SO2 (ppb, 1h), CO (ppm, 8h)
EPA_BREAKPOINTS: Dict[str, List[Tuple[float, float, int, int]]] = {
    "pm25_ugm3": [
        (0.0, 9.0, 0, 50),
        (9.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 125.4, 151, 200),
        (125.5, 225.4, 201, 300),
        (225.5, 325.4, 301, 400),
        (325.5, 500.4, 401, 500),
    ],
    "pm10_ugm3": [
        (0.0, 54.0, 0, 50),
        (55.0, 154.0, 51, 100),
        (155.0, 254.0, 101, 150),
        (255.0, 354.0, 151, 200),
        (355.0, 424.0, 201, 300),
        (425.0, 504.0, 301, 400),
        (505.0, 604.0, 401, 500),
    ],
    "o3_ppb": [
        (0.0, 54.0, 0, 50),
        (55.0, 70.0, 51, 100),
        (71.0, 85.0, 101, 150),
        (86.0, 105.0, 151, 200),
        (106.0, 200.0, 201, 300),
        (201.0, 404.0, 301, 400),
        (405.0, 604.0, 401, 500),
    ],
    "no2_ppb": [
        (0.0, 53.0, 0, 50),
        (54.0, 100.0, 51, 100),
        (101.0, 360.0, 101, 150),
        (361.0, 649.0, 151, 200),
        (650.0, 1249.0, 201, 300),
        (1250.0, 1649.0, 301, 400),
        (1650.0, 2049.0, 401, 500),
    ],
    "so2_ppb": [
        (0.0, 35.0, 0, 50),
        (36.0, 75.0, 51, 100),
        (76.0, 185.0, 101, 150),
        (186.0, 304.0, 151, 200),
        (305.0, 604.0, 201, 300),
        (605.0, 804.0, 301, 400),
        (805.0, 1004.0, 401, 500),
    ],
    "co_ppm": [
        (0.0, 4.4, 0, 50),
        (4.5, 9.4, 51, 100),
        (9.5, 12.4, 101, 150),
        (12.5, 15.4, 151, 200),
        (15.5, 30.4, 201, 300),
        (30.5, 40.4, 301, 400),
        (40.5, 50.4, 401, 500),
    ],
}

POLLUTANT_LABELS: Dict[str, str] = {
    "pm25_ugm3": "PM2.5",
    "pm10_ugm3": "PM10",
    "o3_ppb": "O3",
    "no2_ppb": "NO2",
    "so2_ppb": "SO2",
    "co_ppm": "CO",
}

AQI_CATEGORIES: List[Tuple[int, int, str, str]] = [
    (0, 50, "Good", "#16a34a"),
    (51, 100, "Moderate", "#eab308"),
    (101, 150, "Unhealthy for Sensitive Groups", "#f97316"),
    (151, 200, "Unhealthy", "#dc2626"),
    (201, 300, "Very Unhealthy", "#7c3aed"),
    (301, 500, "Hazardous", "#7f1d1d"),
]


def _truncate_concentration(pollutant: str, values: np.ndarray) -> np.ndarray:
    """Apply EPA concentration truncation conventions before breakpoint lookup."""
    arr = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    if pollutant in ("pm25_ugm3", "co_ppm"):
        return np.floor(arr * 10.0 + 1e-9) / 10.0
    return np.floor(arr + 1e-9)


def compute_sub_index(pollutant: str, concentration: float | np.ndarray) -> float | np.ndarray:
    """Compute EPA AQI sub-index for a single pollutant scalar or NumPy array."""
    if pollutant not in EPA_BREAKPOINTS:
        raise ValueError(f"Unsupported pollutant '{pollutant}'.")

    is_scalar = np.ndim(concentration) == 0
    vals = _truncate_concentration(pollutant, np.atleast_1d(concentration))
    bps = EPA_BREAKPOINTS[pollutant]
    result = np.full_like(vals, fill_value=500.0, dtype=np.float64)

    for idx, (c_lo, c_hi, i_lo, i_hi) in enumerate(bps):
        # Include tiny gaps between truncated intervals smoothly in the upper bracket
        prev_hi = bps[idx - 1][1] if idx > 0 else -1.0
        mask = (vals > prev_hi) & (vals <= c_hi) if idx > 0 else (vals >= 0.0) & (vals <= c_hi)
        if np.any(mask):
            clipped = np.clip(vals[mask], c_lo, c_hi)
            result[mask] = ((i_hi - i_lo) / (c_hi - c_lo)) * (clipped - c_lo) + i_lo

    result = np.clip(np.rint(result), 0.0, 500.0)
    return float(result[0]) if is_scalar else result


def aqi_to_category(aqi: float) -> str:
    """Map numeric AQI value to official US EPA health concern category."""
    val = int(round(max(aqi, 0.0)))
    for lo, hi, label, _ in AQI_CATEGORIES:
        if lo <= val <= hi:
            return label
    return "Hazardous"


def aqi_to_color(aqi: float) -> str:
    """Map numeric AQI value to standard EPA color hex code."""
    val = int(round(max(aqi, 0.0)))
    for lo, hi, _, color in AQI_CATEGORIES:
        if lo <= val <= hi:
            return color
    return "#7f1d1d"


def compute_composite_aqi_df(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-pollutant sub-indices, composite AQI, dominant pollutant, and category."""
    out = df.copy()
    sub_cols: List[str] = []
    label_names: List[str] = []

    for col, short_name in POLLUTANT_LABELS.items():
        if col in out.columns:
            sub_col = f"aqi_{short_name.lower().replace('.', '')}"
            out[sub_col] = compute_sub_index(col, out[col].to_numpy(dtype=np.float64))
            sub_cols.append(sub_col)
            label_names.append(short_name)

    if not sub_cols:
        raise ValueError("DataFrame must contain at least one recognized criteria pollutant column.")

    sub_matrix = out[sub_cols].to_numpy(dtype=np.float64)
    max_idx = np.argmax(sub_matrix, axis=1)
    out["aqi"] = np.max(sub_matrix, axis=1)
    out["dominant_pollutant"] = [label_names[i] for i in max_idx]
    out["aqi_category"] = [aqi_to_category(v) for v in out["aqi"]]
    return out
