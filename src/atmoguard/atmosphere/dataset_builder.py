"""Physics-informed multi-year (2019-2024) urban air quality dataset generator.

Synthesizes daily air quality and meteorological monitoring records across six
distinct US urban airsheds, embedding realistic boundary-layer dispersion physics:
  - Ventilation coefficient V = u * h_PBL governing particulate accumulation (C ~ E / V^gamma)
  - Winter cold-pool thermal inversions in intermountain basins (Salt Lake Valley, Denver)
  - Summer photochemical ozone (O3) formation driven by insolation, temperature, & NO2
  - Wet scavenging / precipitation washout of particulates (exp(-lambda * P))
  - Weekly anthropogenic traffic cycles, multi-year policy emission reductions,
    2020 spring mobility dip, and episodic wildfire smoke / desert dust events.

Also injects realistic raw-sensor anomalies (missing values, zero-drift negatives,
extreme glitches, duplicate timestamps, inconsistent text/date formats) so that
the cleaning pipeline performs authentic, auditable preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from atmoguard.atmosphere.epa_aqi import compute_composite_aqi_df


@dataclass(frozen=True)
class RegionProfile:
    """Physical geography and emission climatology for an urban monitoring airshed."""

    name: str
    climate_regime: str
    lat: float
    lon: float
    elevation_m: float
    mean_temp_c: float
    temp_amp_c: float
    mean_humidity: float
    mean_wind_ms: float
    precip_prob: float
    base_pbl_m: float
    winter_inversion_factor: float
    base_pm25: float
    base_pm10: float
    base_no2: float
    base_so2: float
    base_co: float
    base_o3: float
    wildfire_prob: float
    dust_prob: float


REGIONS: Dict[str, RegionProfile] = {
    "Los Angeles Basin": RegionProfile(
        name="Los Angeles Basin",
        climate_regime="Coastal Basin",
        lat=34.0522,
        lon=-118.2437,
        elevation_m=89.0,
        mean_temp_c=19.2,
        temp_amp_c=6.8,
        mean_humidity=62.0,
        mean_wind_ms=3.1,
        precip_prob=0.10,
        base_pbl_m=720.0,
        winter_inversion_factor=0.32,
        base_pm25=14.8,
        base_pm10=33.0,
        base_no2=28.0,
        base_so2=3.5,
        base_co=0.85,
        base_o3=54.0,
        wildfire_prob=0.018,
        dust_prob=0.004,
    ),
    "Salt Lake Valley": RegionProfile(
        name="Salt Lake Valley",
        climate_regime="Intermountain Basin",
        lat=40.7608,
        lon=-111.8910,
        elevation_m=1288.0,
        mean_temp_c=11.8,
        temp_amp_c=14.2,
        mean_humidity=52.0,
        mean_wind_ms=2.8,
        precip_prob=0.22,
        base_pbl_m=680.0,
        winter_inversion_factor=0.68,
        base_pm25=13.5,
        base_pm10=29.0,
        base_no2=24.0,
        base_so2=4.2,
        base_co=0.72,
        base_o3=49.0,
        wildfire_prob=0.015,
        dust_prob=0.008,
    ),
    "Phoenix Valley": RegionProfile(
        name="Phoenix Valley",
        climate_regime="Arid Desert Basin",
        lat=33.4484,
        lon=-112.0740,
        elevation_m=331.0,
        mean_temp_c=24.5,
        temp_amp_c=12.0,
        mean_humidity=31.0,
        mean_wind_ms=2.9,
        precip_prob=0.07,
        base_pbl_m=980.0,
        winter_inversion_factor=0.35,
        base_pm25=12.4,
        base_pm10=52.0,
        base_no2=23.5,
        base_so2=3.1,
        base_co=0.76,
        base_o3=56.0,
        wildfire_prob=0.008,
        dust_prob=0.024,
    ),
    "Houston Ship Channel": RegionProfile(
        name="Houston Ship Channel",
        climate_regime="Gulf Industrial Coast",
        lat=29.7604,
        lon=-95.3698,
        elevation_m=15.0,
        mean_temp_c=21.4,
        temp_amp_c=8.5,
        mean_humidity=74.0,
        mean_wind_ms=3.6,
        precip_prob=0.29,
        base_pbl_m=840.0,
        winter_inversion_factor=0.22,
        base_pm25=12.8,
        base_pm10=28.0,
        base_no2=26.5,
        base_so2=10.8,
        base_co=0.70,
        base_o3=48.0,
        wildfire_prob=0.004,
        dust_prob=0.003,
    ),
    "Denver Front Range": RegionProfile(
        name="Denver Front Range",
        climate_regime="High-Altitude Foothills",
        lat=39.7392,
        lon=-104.9903,
        elevation_m=1609.0,
        mean_temp_c=10.8,
        temp_amp_c=13.5,
        mean_humidity=48.0,
        mean_wind_ms=3.8,
        precip_prob=0.21,
        base_pbl_m=890.0,
        winter_inversion_factor=0.46,
        base_pm25=10.6,
        base_pm10=27.0,
        base_no2=21.0,
        base_so2=3.8,
        base_co=0.64,
        base_o3=52.0,
        wildfire_prob=0.014,
        dust_prob=0.007,
    ),
    "Chicago Metro": RegionProfile(
        name="Chicago Metro",
        climate_regime="Great Lakes Continental",
        lat=41.8781,
        lon=-87.6298,
        elevation_m=181.0,
        mean_temp_c=10.4,
        temp_amp_c=14.6,
        mean_humidity=67.0,
        mean_wind_ms=4.5,
        precip_prob=0.31,
        base_pbl_m=860.0,
        winter_inversion_factor=0.30,
        base_pm25=11.4,
        base_pm10=24.0,
        base_no2=22.5,
        base_so2=6.4,
        base_co=0.62,
        base_o3=41.0,
        wildfire_prob=0.005,
        dust_prob=0.002,
    ),
}


def _ar1_process(n: int, phi: float, scale: float, rng: np.random.Generator) -> np.ndarray:
    """Generate a stationary AR(1) synoptic weather anomaly series."""
    innov_std = scale * np.sqrt(max(1.0 - phi ** 2, 1e-6))
    x = np.zeros(n, dtype=np.float64)
    x[0] = rng.normal(0.0, scale)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal(0.0, innov_std)
    return x


def _generate_region_clean_series(
    profile: RegionProfile,
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulate daily meteorology and criteria pollutants for one urban airshed."""
    n = len(dates)
    doy = dates.day_of_year.to_numpy(dtype=np.float64)
    dow = dates.day_of_week.to_numpy(dtype=np.float64)
    year_frac = (dates - dates[0]).days.to_numpy(dtype=np.float64) / 365.25

    # Seasonal phase: peak summer around day ~200 (mid-July)
    summer_wave = np.cos(2.0 * np.pi * (doy - 200.0) / 365.25)
    winter_wave = -summer_wave

    # Synoptic weather AR(1) persistence (2-4 day weather fronts)
    temp_anom = _ar1_process(n, phi=0.72, scale=3.2, rng=rng)
    wind_anom = _ar1_process(n, phi=0.55, scale=1.05, rng=rng)
    pbl_anom = _ar1_process(n, phi=0.68, scale=140.0, rng=rng)

    temp_c = profile.mean_temp_c + profile.temp_amp_c * summer_wave + temp_anom
    humidity_pct = np.clip(
        profile.mean_humidity
        - 8.0 * summer_wave
        - 0.7 * temp_anom
        + _ar1_process(n, phi=0.58, scale=9.5, rng=rng),
        10.0,
        98.0,
    )
    wind_speed_ms = np.clip(
        profile.mean_wind_ms + 0.45 * winter_wave + wind_anom,
        0.55,
        13.5,
    )

    # Precipitation (zero-inflated gamma) -> wets out particulates
    rain_occur = rng.random(n) < np.clip(
        profile.precip_prob * (1.0 + 0.25 * (humidity_pct - profile.mean_humidity) / 25.0),
        0.02,
        0.75,
    )
    precip_mm = np.where(rain_occur, rng.gamma(shape=1.4, scale=5.2, size=n), 0.0)

    # Planetary Boundary Layer height (m): contracts during cold winter inversions & calm winds
    inversion_penalty = np.clip(
        profile.winter_inversion_factor * np.maximum(winter_wave, 0.0) * (1.0 + np.maximum(-wind_anom, 0.0) * 0.45),
        0.0,
        0.72,
    )
    pbl_height_m = np.clip(
        profile.base_pbl_m * (1.0 + 0.28 * summer_wave) * (1.0 - inversion_penalty) + pbl_anom,
        160.0,
        2200.0,
    )
    # Atmospheric Ventilation Coefficient V = u * h_PBL (m^2/s)
    ventilation = wind_speed_ms * pbl_height_m
    ref_vent = profile.mean_wind_ms * profile.base_pbl_m
    # Box-model dispersion factor: low ventilation traps pollutants
    dispersion_factor = np.clip((ref_vent / np.maximum(ventilation, 120.0)) ** 0.52, 0.45, 2.75)

    # Wet deposition scavenging factor for aerosols
    washout_pm = np.exp(-0.075 * np.minimum(precip_mm, 25.0))
    washout_gas = np.exp(-0.025 * np.minimum(precip_mm, 25.0))

    # Anthropogenic emission modulation: weekday commuter bump, 2020 spring dip, gradual clean-air trend
    weekday_factor = np.where(dow < 5, 1.05, 0.88)
    policy_trend = 1.0 - 0.022 * year_frac
    covid_dip = np.where(
        (dates >= pd.Timestamp("2020-03-18")) & (dates <= pd.Timestamp("2020-06-15")),
        0.76,
        1.0,
    )
    anthro_scale = weekday_factor * policy_trend * covid_dip

    # Episodic wildfire smoke (late summer/autumn) & desert dust storms (spring/summer)
    smoke_plume = np.zeros(n, dtype=np.float64)
    dust_event = np.zeros(n, dtype=np.float64)
    for t in range(n):
        if 195 <= doy[t] <= 305 and rng.random() < profile.wildfire_prob:
            dur = int(rng.integers(3, 8))
            peak = rng.uniform(28.0, 92.0)
            for k in range(min(dur, n - t)):
                smoke_plume[t + k] += peak * np.exp(-0.45 * k)
        if 90 <= doy[t] <= 265 and rng.random() < profile.dust_prob and wind_speed_ms[t] > 3.6:
            dur = int(rng.integers(1, 4))
            peak = rng.uniform(55.0, 145.0)
            for k in range(min(dur, n - t)):
                dust_event[t + k] += peak * np.exp(-0.65 * k)

    # Synoptic chemical persistence AR(1)
    pm_persist = _ar1_process(n, phi=0.66, scale=1.0, rng=rng)
    o3_persist = _ar1_process(n, phi=0.58, scale=1.0, rng=rng)

    # Criteria pollutant concentrations
    heating_winter = 1.0 + 0.28 * np.maximum(winter_wave, 0.0)
    pm25 = (
        profile.base_pm25
        * dispersion_factor
        * washout_pm
        * anthro_scale
        * heating_winter
        * np.exp(0.14 * pm_persist)
        + smoke_plume * washout_pm
        + 0.14 * dust_event * washout_pm
    )
    pm25 = np.clip(pm25 + rng.normal(0.0, 1.1, size=n), 1.5, 290.0)

    pm10 = (
        profile.base_pm10
        * (0.75 * dispersion_factor + 0.25)
        * washout_pm
        * anthro_scale
        * np.exp(0.13 * pm_persist)
        + 1.35 * smoke_plume * washout_pm
        + dust_event * washout_pm
        + 0.55 * pm25
    )
    pm10 = np.clip(np.maximum(pm10 + rng.normal(0.0, 2.2, size=n), pm25 * 1.15), 4.0, 460.0)

    no2 = (
        profile.base_no2
        * (dispersion_factor ** 0.85)
        * washout_gas
        * anthro_scale
        * (1.0 + 0.22 * winter_wave)
        * np.exp(0.12 * pm_persist)
    )
    no2 = np.clip(no2 + rng.normal(0.0, 1.8, size=n), 2.0, 145.0)

    so2 = (
        profile.base_so2
        * (dispersion_factor ** 0.75)
        * washout_gas
        * policy_trend
        * (1.0 + 0.18 * winter_wave)
        * np.exp(0.16 * _ar1_process(n, phi=0.48, scale=1.0, rng=rng))
    )
    so2 = np.clip(so2 + rng.normal(0.0, 0.5, size=n), 0.3, 65.0)

    co = (
        profile.base_co
        * (dispersion_factor ** 0.80)
        * anthro_scale
        * (1.0 + 0.20 * winter_wave)
        * np.exp(0.10 * pm_persist)
        + 0.015 * smoke_plume
    )
    co = np.clip(co + rng.normal(0.0, 0.06, size=n), 0.1, 8.5)

    # Photochemical ozone (O3): rises strongly with summer solar irradiance & temperature,
    # suppressed by rain/cloud cover and excessive wind ventilation
    solar_drive = np.clip(0.62 + 0.45 * summer_wave, 0.25, 1.25)
    temp_drive = np.clip(1.0 + 0.022 * (temp_c - profile.mean_temp_c), 0.55, 1.55)
    cloud_suppress = np.exp(-0.04 * np.minimum(precip_mm, 15.0))
    precursor_boost = 0.82 + 0.18 * np.clip(no2 / max(profile.base_no2, 1.0), 0.5, 1.7)
    stagnation_o3 = np.clip((profile.mean_wind_ms / np.maximum(wind_speed_ms, 1.0)) ** 0.22, 0.75, 1.35)
    o3 = (
        profile.base_o3
        * solar_drive
        * temp_drive
        * cloud_suppress
        * precursor_boost
        * stagnation_o3
        * (1.0 - 0.010 * year_frac)
        * np.exp(0.09 * o3_persist)
        + 0.12 * smoke_plume
    )
    o3 = np.clip(o3 + rng.normal(0.0, 2.0, size=n), 8.0, 145.0)

    df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "region": profile.name,
            "climate_regime": profile.climate_regime,
            "latitude": profile.lat,
            "longitude": profile.lon,
            "elevation_m": profile.elevation_m,
            "temp_c": np.round(temp_c, 2),
            "humidity_pct": np.round(humidity_pct, 1),
            "wind_speed_ms": np.round(wind_speed_ms, 2),
            "precip_mm": np.round(precip_mm, 2),
            "pbl_height_m": np.round(pbl_height_m, 1),
            "pm25_ugm3": np.round(pm25, 2),
            "pm10_ugm3": np.round(pm10, 2),
            "no2_ppb": np.round(no2, 2),
            "so2_ppb": np.round(so2, 2),
            "co_ppm": np.round(co, 3),
            "o3_ppb": np.round(o3, 2),
        }
    )
    return df


def generate_raw_multiyear_dataset(
    start_date: str = "2019-01-01",
    end_date: str = "2024-12-31",
    seed: int = 2024,
    inject_dirty_artifacts: bool = True,
) -> pd.DataFrame:
    """Generate the 6-region multi-year dataset with optional realistic raw-sensor artifacts."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")

    frames: List[pd.DataFrame] = []
    for profile in REGIONS.values():
        frames.append(_generate_region_clean_series(profile, dates, rng))

    df = pd.concat(frames, ignore_index=True)
    df = compute_composite_aqi_df(df)
    # Keep raw schema focused on observed station fields + reported AQI
    raw_cols = [
        "date",
        "region",
        "climate_regime",
        "latitude",
        "longitude",
        "elevation_m",
        "temp_c",
        "humidity_pct",
        "wind_speed_ms",
        "precip_mm",
        "pbl_height_m",
        "pm25_ugm3",
        "pm10_ugm3",
        "no2_ppb",
        "so2_ppb",
        "co_ppm",
        "o3_ppb",
        "aqi",
    ]
    df = df[raw_cols].copy()

    if not inject_dirty_artifacts:
        return df

    n = len(df)
    pollutant_cols = ["pm25_ugm3", "pm10_ugm3", "no2_ppb", "so2_ppb", "co_ppm", "o3_ppb"]
    meteo_cols = ["temp_c", "humidity_pct", "wind_speed_ms", "pbl_height_m"]

    # 1. Missing sensor readings (~2.5% per pollutant/meteo channel + short 2-day outages)
    for col in pollutant_cols + meteo_cols:
        miss_mask = rng.random(n) < 0.022
        df.loc[miss_mask, col] = np.nan

    # 2. Zero-drift negative sensor values (~0.4% in pollutants)
    for col in ["pm25_ugm3", "no2_ppb", "so2_ppb", "o3_ppb"]:
        neg_idx = rng.choice(n, size=max(1, int(0.004 * n)), replace=False)
        df.loc[neg_idx, col] = -rng.uniform(0.5, 4.8, size=len(neg_idx))

    # 3. Unphysical sensor glitch spikes (~0.3%)
    spike_idx_pm = rng.choice(n, size=max(1, int(0.003 * n)), replace=False)
    df.loc[spike_idx_pm, "pm25_ugm3"] = rng.uniform(750.0, 1950.0, size=len(spike_idx_pm))
    spike_idx_hum = rng.choice(n, size=max(1, int(0.002 * n)), replace=False)
    df.loc[spike_idx_hum, "humidity_pct"] = rng.uniform(108.0, 145.0, size=len(spike_idx_hum))
    spike_idx_o3 = rng.choice(n, size=max(1, int(0.002 * n)), replace=False)
    df.loc[spike_idx_o3, "o3_ppb"] = rng.uniform(420.0, 650.0, size=len(spike_idx_o3))

    # 4. Inconsistent region casing / stray whitespace on ~1.5% of rows
    messy_region_idx = rng.choice(n, size=max(1, int(0.015 * n)), replace=False)
    for idx in messy_region_idx:
        val = str(df.at[idx, "region"])
        df.at[idx, "region"] = f"  {val.lower()} " if idx % 2 == 0 else f" {val.upper()}"

    # 5. Mixed date formats on ~1.2% of rows (e.g. MM/DD/YYYY)
    messy_date_idx = rng.choice(n, size=max(1, int(0.012 * n)), replace=False)
    parsed_dates = pd.to_datetime(df.loc[messy_date_idx, "date"])
    df.loc[messy_date_idx, "date"] = parsed_dates.dt.strftime("%m/%d/%Y")

    # 6. Duplicate station-date rows (~0.5%)
    dup_rows = df.sample(n=max(1, int(0.005 * n)), random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)

    return df
