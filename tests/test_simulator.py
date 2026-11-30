import pandas as pd
import pytest

from src.simulator import (
    apply_scenario,
    compare_scenarios,
    validate_scenario_inputs,
    build_scenario_summary,
)


@pytest.fixture
def sample_features():
    return pd.DataFrame({
        "usd_sell_mean": [50.0],
        "headline_inflation_mom": [2.0],
        "cairo_temp_mean": [30.0],
    })


def test_apply_scenario(sample_features):
    result = apply_scenario(
        sample_features,
        usd_change_pct=10,
        inflation_change_pct=1,
        temperature_change=2,
    )

    assert result.iloc[0]["usd_sell_mean"] == pytest.approx(55.0)
    assert result.iloc[0]["headline_inflation_mom"] == 3.0
    assert result.iloc[0]["cairo_temp_mean"] == 32.0


def test_original_data_unchanged(sample_features):
    original = sample_features.copy()

    apply_scenario(
        sample_features,
        usd_change_pct=10,
        inflation_change_pct=1,
        temperature_change=2,
    )

    pd.testing.assert_frame_equal(sample_features, original)


def test_compare_scenarios(sample_features):
    result = compare_scenarios(
        sample_features,
        usd_change_pct=10,
        inflation_change_pct=1,
        temperature_change=2,
    )

    assert result["comparison"].loc["usd_sell_mean", "difference"] == pytest.approx(5.0)
    assert result["comparison"].loc["headline_inflation_mom", "difference"] == 1.0
    assert result["comparison"].loc["cairo_temp_mean", "difference"] == 2.0


@pytest.mark.parametrize(
    "usd,inflation,temp",
    [
        (150, 5, 2),
        (10, 25, 2),
        (10, 5, 25),
        (-150, 5, 2),
    ],
)
def test_invalid_inputs_rejected(usd, inflation, temp):
    with pytest.raises(ValueError):
        validate_scenario_inputs(usd, inflation, temp)


def test_valid_inputs_accepted():
    validate_scenario_inputs(10, 5, 2)

def test_extended_scenario_features():
    df = pd.DataFrame({
        "usd_sell_mean": [50.0],
        "usd_buy_mean": [49.0],
        "usd_volatility": [2.0],
        "usd_mom_pct": [3.0],
        "headline_inflation_mom": [2.0],
        "core_inflation_mom": [1.5],
        "cbe_deposit_rate": [10.0],
        "cbe_lending_rate": [11.0],
        "cairo_temp_mean": [30.0],
        "nat_agro_temp_mean": [25.0],
    })

    result = apply_scenario(
        df,
        usd_change_pct=10,
        usd_buy_change_pct=5,
        usd_volatility_change_pct=20,
        usd_mom_change_pct=10,
        inflation_change_pct=1,
        core_inflation_change_pct=0.5,
        deposit_rate_change=1,
        lending_rate_change=1,
        temperature_change=2,
        agro_temperature_change=3,
    )

    assert result.iloc[0]["usd_sell_mean"] == pytest.approx(55.0)
    assert result.iloc[0]["usd_buy_mean"] == pytest.approx(51.45)
    assert result.iloc[0]["usd_volatility"] == pytest.approx(2.4)
    assert result.iloc[0]["usd_mom_pct"] == pytest.approx(3.3)
    assert result.iloc[0]["headline_inflation_mom"] == 3.0
    assert result.iloc[0]["core_inflation_mom"] == 2.0
    assert result.iloc[0]["cbe_deposit_rate"] == 11.0
    assert result.iloc[0]["cbe_lending_rate"] == 12.0
    assert result.iloc[0]["cairo_temp_mean"] == 32.0
    assert result.iloc[0]["nat_agro_temp_mean"] == 28.0
def test_extended_invalid_inputs():
    df = pd.DataFrame({
        "usd_buy_mean": [49.0],
        "usd_volatility": [2.0],
        "cbe_deposit_rate": [10.0],
    })

    with pytest.raises(ValueError):
        apply_scenario(df, usd_buy_change_pct=150)

    with pytest.raises(ValueError):
        apply_scenario(df, usd_volatility_change_pct=150)

    with pytest.raises(ValueError):
        apply_scenario(df, deposit_rate_change=25)
def test_full_row_comparison_preserves_metadata():
    df = pd.DataFrame({
        "filter_id": ["VEG001"],
        "category_en": ["Vegetables & Fruits"],
        "date": pd.to_datetime(["2025-01-01"]),
        "usd_sell_mean": [50.0],
        "headline_inflation_mom": [2.0],
        "cairo_temp_mean": [30.0],
    })

    result = compare_scenarios(
        df,
        usd_change_pct=10,
        inflation_change_pct=1,
        temperature_change=2,
    )

    assert result["scenario"]["category_en"].iloc[0] == "Vegetables & Fruits"
    assert result["scenario"]["filter_id"].iloc[0] == "VEG001"
    assert result["scenario"]["date"].iloc[0] == df["date"].iloc[0]
    assert len(result["comparison"]) == 3
def test_build_scenario_summary():
    comparison = pd.DataFrame(
        {
            "baseline": [50.12345],
            "scenario": [55.12345],
            "difference": [5.0],
        },
        index=["usd_sell_mean"],
    )

    result = build_scenario_summary(comparison)

    assert "Original Value" in result.columns
    assert "Scenario Value" in result.columns
    assert "Change" in result.columns
    assert result.iloc[0]["Original Value"] == 50.123
    assert result.iloc[0]["Scenario Value"] == 55.123