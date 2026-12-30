# AtmoGuard-AI: Coupled Urban Air Quality Forecasting & Industrial Equipment Fault Intelligence

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Regression%20%26%20Classification-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Visual%20Analytics-3F4F75?logo=plotly&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-16a34a)

**AtmoGuard-AI** is an end-to-end physics-informed machine learning and visual analytics platform that couples **multi-year urban air quality forecasting** with **predictive fault detection and fail-safe monitoring for industrial air-handling equipment**. Rather than treating environmental telemetry and rotating machinery diagnostics in isolation, AtmoGuard-AI explicitly models how ambient particulate loading ($\text{PM}_{2.5}, \text{PM}_{10}$), boundary-layer dispersion, and outdoor temperature ($T_{\text{amb}}$) foul cooling paths, elevate motor thermal resistance, accelerate bearing/lubrication wear, and trigger deterministic safe-shutdown interlocks.

---

## System Architecture (Closed-Loop Environmental → Equipment Coupling)

```mermaid
flowchart LR
    A[Multi-Year Urban Telemetry<br/>2019–2024, 6 Basins] --> B[Data Cleaning & US EPA AQI Engine<br/>13,217 → 13,152 Clean Records]
    B --> C[Chronological AQI Forecaster<br/>Boundary-Layer Ventilation V = u·h_PBL<br/>2024 Test R² = 0.751, +47.5% Skill]
    C --> D[Coupled Physics Engine<br/>R_th = R_th0·(1 + fouling(PM2.5, PM10))<br/>C_th dT/dt = P_loss - (T - T_amb)/R_th]
    D --> E[Blower Vibro-Thermal Telemetry<br/>2048 Hz Accel + 32 Hz Thermocouple]
    E --> F{Deterministic Fail-Safe Interlock<br/>Missing, Frozen, Saturated, T >= 95°C}
    F -- "Hazard Detected" --> G[SAFE_SHUTDOWN_ALERT<br/>100% Hazard Recall]
    F -- "Telemetry Healthy" --> H[31-Feature Spectral/Thermal ML Pipeline<br/>94.28% Stress-Test Accuracy]
    H --> I[Unified 5-Tab Streamlit + Plotly<br/>Operations Command Dashboard]
    C --> I
    G --> I
```

---

## Coupled Physical Modeling

1. **Atmospheric Boundary-Layer Dispersion & US EPA AQI** (`atmoguard.atmosphere`):
   - Computes exact 40 CFR Part 58 Appendix G piecewise-linear AQI across 6 criteria pollutants ($\text{PM}_{2.5}, \text{PM}_{10}, \text{O}_3, \text{NO}_2, \text{SO}_2, \text{CO}$).
   - Models particulate dispersion via the **ventilation coefficient** $V = u \cdot h_{\text{PBL}}$ ($C \propto E/V^\gamma$), exponential precipitation wet scavenging ($\exp(-\lambda P)$), winter cold-pool inversions, and photochemical ozone kinetics.
2. **Environmental → Rotating Equipment Physics Coupling** (`atmoguard.coupling`):
   - Ambient intake dust loading ($\text{PM}_{2.5}, \text{PM}_{10}$) and filter age increase effective cooling-fin/filter **thermal resistance** $R_{\text{th}}(\text{PM}_{2.5}, \text{PM}_{10})$ ($r = 0.974$) and shaft static-pressure load $L_{\text{eff}}$.
   - Ambient outdoor temperature $T_{\text{amb}}$ directly enters the motor's lumped-capacitance thermal ODE:
     $$C_{\text{th}}\frac{dT}{dt} = P_{\text{loss}}(L_{\text{eff}}, \omega, \mu) - \frac{T - T_{\text{amb}}}{R_{\text{th}}(\text{PM}_{2.5}, \text{PM}_{10})}$$
3. **Vibro-Thermal Fault Diagnostics & Fail-Safe Interlocks** (`atmoguard.equipment`):
   - Extracts **31 physics-informed features** (RMS, kurtosis, crest factor, Hann-windowed rFFT $0.5\times/1\times/2\times/3\times$ shaft orders, Hilbert high-frequency bearing envelopes, and thermal ramp $dT/dt$).
   - Guards ML inference with deterministic threshold fallback rules triggering `SAFE_SHUTDOWN_ALERT` on missing/NaN dropouts (>10%), frozen sensors, ADC saturation spikes, extreme broadband noise, critical temperature ($\ge 95^\circ\text{C}$), thermal runaway ($dT/dt \ge 0.8^\circ\text{C/s}$), or low-confidence breaches.

---

## Verified Unified Benchmark Results

All metrics below are reproduced by `scripts/run_pipeline.py` and persisted in [`results/unified_benchmark_summary.json`](results/unified_benchmark_summary.json).

### 1. Coupled 2024 Air-Quality → Equipment Stress Simulation (Phoenix Valley, 366 Days)

| Coupled Diagnostic Metric | Verified Value |
| :--- | :---: |
| Mean Blower Peak Housing Temp on Clean Air Days ($\text{AQI} \le 50$) | **53.63 °C** |
| Mean Blower Peak Housing Temp on Unhealthy Days ($\text{AQI} > 100$) | **62.68 °C** (**+9.05 °C rise**) |
| Correlation: Intake $\text{PM}_{2.5}$ vs. Fouled Thermal Resistance $R_{\text{th}}$ | **$r = 0.9737$** |
| Correlation: Ambient AQI vs. Coupled Motor Peak Temp $T_{\max}$ | **$r = 0.3951$** |
| 2024 Operational Breakdown | 321 `NORMAL` days · 45 `FAULT_DETECTED` days |

![Coupled Environmental to Motor Stress](assets/coupled_env_motor_stress.png)

### 2. Multi-Year Air Quality Cleaning & Held-Out 2024 AQI Forecast Benchmark

*Cleaned `13,217` raw records → `13,152` deduplicated daily records across 6 basins (65 duplicates removed, 207 negative-drift values & 91 glitches repaired, 3,118 cells imputed, 0 missing cells). Strict chronological split: Train `2019–2022`, Val `2023`, Test `2024`.*

| Regression Model | 2024 Test MAE | 2024 Test RMSE | 2024 Test $R^2$ | Skill vs. Persistence |
| :--- | :---: | :---: | :---: | :---: |
| Persistence Baseline ($\hat{y}_t = y_{t-1}$) | 14.17 | 21.25 | 0.0971 | +0.000 |
| Ridge Regression | 8.42 | 12.24 | 0.7003 | +0.424 |
| Random Forest Regressor | 7.49 | 11.46 | 0.7372 | +0.461 |
| **Gradient Boosting Regressor** *(Selected on 2023 Val)* | **7.35** | **11.23** | **0.7480** | **+0.472** |
| HistGradientBoosting Regressor | 7.27 | 11.16 | 0.7511 | +0.475 |

![Atmospheric Physics and 2024 AQI Forecast](assets/aqi_forecast_and_physics.png)

### 3. Equipment Fault Classification Stress Tests & Fail-Safe Shutdown Audit

| Stress-Test / Safety Benchmark | Samples / Cases | Verified Performance |
| :--- | :---: | :---: |
| Early Incipient Faults (severity $0.06\text{–}0.32$) | 450 | **97.78% accuracy** |
| Severe Low-SNR Sensor Noise ($-2.5\text{ to }3.0\text{ dB}$) | 450 | **80.67% accuracy** |
| Out-of-Distribution Thermal & Speed Shift ($2600\text{–}4200\text{ RPM}$, $36\text{–}46^\circ\text{C}$) | 450 | **99.11% accuracy** |
| Partial Sensor Packet Dropout (8% missing + noise) | 450 | **99.56% accuracy** |
| **Overall Multi-Regime Stress-Test Performance** | **1,800** | **94.28% accuracy (94.33% macro F1)** |
| **Deterministic Fail-Safe Shutdown Recall** *(Missing, Frozen, Spikes, Extreme Noise, Overtemp)* | **100** | **100.0% (`SAFE_SHUTDOWN_ALERT`)** |

![Equipment Fault Stress Tests](assets/fault_stress_and_confusion.png)

![Fail-Safe Shutdown Timeline](assets/failsafe_shutdown_timeline.png)

---

## Quickstart & Interactive Dashboard

```bash
git clone https://github.com/saqlenshaikh-lab/AtmoGuard-AI.git
cd AtmoGuard-AI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Reproduce cleaning, AQI forecasting, fault ML stress tests, coupling, & plots
python scripts/run_pipeline.py

# 2. Launch the unified 5-tab Streamlit + Plotly command dashboard
streamlit run app.py

# 3. Run the automated verification suite (includes headless Streamlit smoke test)
pytest -v
```

## License

Released under the [MIT License](LICENSE).
