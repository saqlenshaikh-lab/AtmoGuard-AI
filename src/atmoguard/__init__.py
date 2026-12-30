"""AtmoGuard-AI: Coupled Atmospheric AQI Forecasting & Equipment Fault Monitoring."""

from atmoguard.coupling import (
    CoupledOperatingState,
    CoupledRiskAssessment,
    evaluate_coupled_daily_timeline,
    simulate_environmentally_coupled_motor,
)

__all__ = [
    "CoupledOperatingState",
    "CoupledRiskAssessment",
    "evaluate_coupled_daily_timeline",
    "simulate_environmentally_coupled_motor",
]

__version__ = "1.0.0"
