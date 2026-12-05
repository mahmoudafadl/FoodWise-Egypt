"""Shared data loaders for Streamlit pages."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"


@st.cache_data(ttl=600, show_spinner=False)
def load_master_data() -> pd.DataFrame:
    path = PROCESSED_DIR / "master_food_dataset.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=600, show_spinner=False)
def load_weather_regions() -> pd.DataFrame:
    path = PROCESSED_DIR / "weather_regions_monthly.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


# ---- Risk files written by src/train_risk.py (python -m src.train_risk) ----
@st.cache_data(ttl=600, show_spinner=False)
def load_risk_summary() -> pd.DataFrame:
    """One row per item: forecast for the month after the last data month, risk level, drivers, explanation."""
    path = MODELS_DIR / "risk_summary.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["last_data_month", "forecast_month"])


@st.cache_data(ttl=600, show_spinner=False)
def load_alerts() -> pd.DataFrame:
    """Every item and month: out-of-sample backtest rows + the live forecast (source = backtest / live)."""
    path = MODELS_DIR / "alerts.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["date", "forecast_month"])


@st.cache_data(ttl=600, show_spinner=False)
def load_risk_config() -> dict:
    """Cutoffs, ranges and validation numbers."""
    path = MODELS_DIR / "risk_config.json"
    return json.loads(path.read_text()) if path.exists() else {}
