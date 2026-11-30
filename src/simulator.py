
"""What-If simulation utilities for FoodWise Egypt."""

import numpy as np
import pandas as pd


def validate_scenario_inputs(
    usd_change_pct=0.0,
    inflation_change_pct=0.0,
    temperature_change=0.0,
    **additional_changes,
) -> None:
    """Validate all scenario adjustments."""

    changes = {
        "usd_change_pct": usd_change_pct,
        "inflation_change_pct": inflation_change_pct,
        "temperature_change": temperature_change,
        **additional_changes,
    }

    percentage_features = {
        "usd_change_pct",
        "usd_buy_change_pct",
        "usd_volatility_change_pct",
        "usd_mom_change_pct",
    }

    inflation_features = {
        "inflation_change_pct",
        "core_inflation_change_pct",
    }

    temperature_features = {
        "temperature_change",
        "agro_temperature_change",
    }

    interest_features = {
        "deposit_rate_change",
        "lending_rate_change",
    }

    for name, value in changes.items():
        if not isinstance(value, (int, float, np.number)):
            raise ValueError(f"{name} must be numeric.")

        if not np.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")

        if name in percentage_features and not -100 <= value <= 100:
            raise ValueError(f"{name} must be between -100 and +100.")

        if name in inflation_features and not -20 <= value <= 20:
            raise ValueError(f"{name} must be between -20 and +20.")

        if name in temperature_features and not -20 <= value <= 20:
            raise ValueError(f"{name} must be between -20 and +20.")

        if name in interest_features and not -20 <= value <= 20:
            raise ValueError(f"{name} must be between -20 and +20.")


def apply_scenario(
    row_features: pd.DataFrame,
    usd_change_pct: float = 0.0,
    inflation_change_pct: float = 0.0,
    temperature_change: float = 0.0,
    usd_buy_change_pct: float = 0.0,
    usd_volatility_change_pct: float = 0.0,
    usd_mom_change_pct: float = 0.0,
    core_inflation_change_pct: float = 0.0,
    deposit_rate_change: float = 0.0,
    lending_rate_change: float = 0.0,
    agro_temperature_change: float = 0.0,
) -> pd.DataFrame:
    """Apply validated scenario changes without modifying original data."""

    changes = {
        "usd_change_pct": usd_change_pct,
        "inflation_change_pct": inflation_change_pct,
        "temperature_change": temperature_change,
        "usd_buy_change_pct": usd_buy_change_pct,
        "usd_volatility_change_pct": usd_volatility_change_pct,
        "usd_mom_change_pct": usd_mom_change_pct,
        "core_inflation_change_pct": core_inflation_change_pct,
        "deposit_rate_change": deposit_rate_change,
        "lending_rate_change": lending_rate_change,
        "agro_temperature_change": agro_temperature_change,
    }

    validate_scenario_inputs(**changes)

    scenario = row_features.copy()

    percentage_mapping = {
        "usd_sell_mean": usd_change_pct,
        "usd_buy_mean": usd_buy_change_pct,
        "usd_volatility": usd_volatility_change_pct,
        "usd_mom_pct": usd_mom_change_pct,
    }

    additive_mapping = {
        "headline_inflation_mom": inflation_change_pct,
        "core_inflation_mom": core_inflation_change_pct,
        "cbe_deposit_rate": deposit_rate_change,
        "cbe_lending_rate": lending_rate_change,
        "cairo_temp_mean": temperature_change,
        "nat_agro_temp_mean": agro_temperature_change,
    }

    for column, change in percentage_mapping.items():
        if column in scenario.columns:
            scenario[column] *= 1 + change / 100

    for column, change in additive_mapping.items():
        if column in scenario.columns:
            scenario[column] += change

    return scenario


def compare_scenarios(
    row_features: pd.DataFrame,
    **scenario_changes,
) -> dict:
    """Compare numeric baseline and scenario features."""

    if row_features.empty:
        raise ValueError("Cannot compare scenarios using an empty DataFrame.")

    baseline = row_features.copy()

    scenario = apply_scenario(
        row_features=row_features,
        **scenario_changes,
    )

    baseline_numeric = baseline.select_dtypes(include="number")
    scenario_numeric = scenario.select_dtypes(include="number")

    comparison = pd.DataFrame({
        "baseline": baseline_numeric.iloc[0],
        "scenario": scenario_numeric.iloc[0],
    })

    comparison["difference"] = (
        comparison["scenario"] - comparison["baseline"]
    )

    return {
        "baseline": baseline,
        "scenario": scenario,
        "comparison": comparison,
    }
def build_scenario_summary(comparison: pd.DataFrame) -> pd.DataFrame:
    """Build a clean summary table for Streamlit visualization."""

    summary = comparison.copy()

    summary = summary.rename(columns={
        "baseline": "Original Value",
        "scenario": "Scenario Value",
        "difference": "Change",
    })

    summary = summary.round(3)

    return summary