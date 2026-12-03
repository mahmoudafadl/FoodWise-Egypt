"""Live external API connectors, daily storage, and optional CBE scraper for FoodWise Egypt.

Provides:
1. Pure (Streamlit-free) daily fetchers & CSV upsert helpers for automated scripts:
   - USD/EGP exchange rate (`open.er-api.com`)
   - 4-region daily agricultural weather (`open-meteo.com`)
   - Best-effort CBE macro scraper (`cbe.org.eg`) with safe fallback
2. Cached Streamlit wrappers (`get_current_usd`, `get_region_forecast`) for UI pages.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
import re
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT_DIR = Path(__file__).resolve().parents[1]
LIVE_DIR = ROOT_DIR / "data" / "live"
DAILY_USD_PATH = LIVE_DIR / "daily_usd.csv"
DAILY_WEATHER_PATH = LIVE_DIR / "daily_weather_4regions.csv"

EGYPT_REGIONS: dict[str, dict[str, float]] = {
    "Greater_Cairo": {"lat": 30.0444, "lon": 31.2357},
    "West_Delta_Beheira": {"lat": 30.8481, "lon": 30.3436},
    "East_Delta_Sharqia": {"lat": 30.5877, "lon": 31.5020},
    "Upper_Egypt_Minya": {"lat": 28.1099, "lon": 30.7503},
}

WEATHER_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "relative_humidity_2m_mean",
]

DAILY_USD_COLUMNS = ["date", "usd_buy", "usd_sell", "source"]
DAILY_WEATHER_COLUMNS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "time",
    "region",
]


def create_api_session() -> requests.Session:
    """Create a requests Session with bounded retries for transient API errors."""
    session = requests.Session()
    retry_strategy = Retry(
        total=2,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "FoodWise-Egypt/1.0"})
    return session


API_SESSION = create_api_session()


# ---------------------------------------------------------------------------
# Pure API fetchers (used by scripts and Streamlit wrappers)
# ---------------------------------------------------------------------------
def fetch_usd_egp_rate() -> float:
    """Fetch and validate live USD/EGP exchange rate."""
    url = "https://open.er-api.com/v6/latest/USD"
    resp = API_SESSION.get(url, timeout=8)
    resp.raise_for_status()
    data = resp.json()

    if data.get("result") != "success":
        raise ValueError("Exchange Rate API returned an unsuccessful response")

    rate = float(data["rates"]["EGP"])
    if not 1 <= rate <= 200:
        raise ValueError(f"Invalid USD/EGP exchange rate: {rate}")
    return round(rate, 4)


def fetch_region_forecast_raw(lat: float, lon: float) -> dict[str, Any]:
    """Fetch 14-day Open-Meteo daily forecast for one coordinate pair."""
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&forecast_days=14&timezone=Africa%2FCairo"
    )
    resp = API_SESSION.get(url, timeout=8)
    resp.raise_for_status()
    return resp.json()


def _fetch_open_meteo_range(lat: float, lon: float, start_str: str, end_str: str, use_archive: bool) -> pd.DataFrame:
    base_url = (
        "https://archive-api.open-meteo.com/v1/archive"
        if use_archive
        else "https://api.open-meteo.com/v1/forecast"
    )
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_str,
        "end_date": end_str,
        "daily": WEATHER_DAILY_VARS,
        "timezone": "Africa/Cairo",
    }
    resp = API_SESSION.get(base_url, params=params, timeout=15)
    resp.raise_for_status()
    payload = resp.json()
    daily = payload.get("daily")
    if not daily or not daily.get("time"):
        return pd.DataFrame(columns=["time"] + WEATHER_DAILY_VARS)
    df = pd.DataFrame(daily)
    for col in WEATHER_DAILY_VARS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def fetch_4region_daily_weather(
    start_date: str | date,
    end_date: str | date,
) -> pd.DataFrame:
    """
    Fetch daily weather for all 4 strategic Egyptian regions across [start_date, end_date].

    Uses Open-Meteo archive for dates older than 5 days and Open-Meteo forecast endpoint
    for recent days (since ERA5 archive has a ~2-5 day lag), then merges without duplicates.
    """
    start_dt = pd.Timestamp(start_date).date()
    end_dt = pd.Timestamp(end_date).date()
    if start_dt > end_dt:
        return pd.DataFrame(columns=DAILY_WEATHER_COLUMNS)

    recent_cutoff = date.today() - timedelta(days=5)
    frames: list[pd.DataFrame] = []

    for region, coords in EGYPT_REGIONS.items():
        reg_parts: list[pd.DataFrame] = []
        if start_dt <= recent_cutoff:
            arch_end = min(end_dt, recent_cutoff)
            try:
                part = _fetch_open_meteo_range(
                    coords["lat"], coords["lon"], start_dt.isoformat(), arch_end.isoformat(), use_archive=True
                )
                if not part.empty:
                    reg_parts.append(part)
            except Exception:
                pass

        if end_dt > recent_cutoff:
            fc_start = max(start_dt, recent_cutoff - timedelta(days=2))
            try:
                part = _fetch_open_meteo_range(
                    coords["lat"], coords["lon"], fc_start.isoformat(), end_dt.isoformat(), use_archive=False
                )
                if not part.empty:
                    reg_parts.append(part)
            except Exception:
                pass

        if not reg_parts:
            continue

        reg_df = pd.concat(reg_parts, ignore_index=True)
        reg_df = reg_df.dropna(subset=["temperature_2m_mean", "temperature_2m_max", "temperature_2m_min"])
        if reg_df.empty:
            continue

        # Validate physical bounds before saving
        valid_temp = reg_df["temperature_2m_max"].between(-20, 60) & reg_df["temperature_2m_min"].between(-20, 60)
        reg_df = reg_df[valid_temp].copy()
        reg_df["region"] = region
        reg_df = reg_df.drop_duplicates(subset=["time", "region"], keep="last")
        frames.append(reg_df[DAILY_WEATHER_COLUMNS])

    if not frames:
        return pd.DataFrame(columns=DAILY_WEATHER_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["time", "region"]).reset_index(drop=True)


def fetch_cbe_macro_latest() -> dict[str, Any]:
    """
    Best-effort scrape of latest monthly CBE inflation & MPC policy rates from cbe.org.eg.

    Returns an empty dict if CBE is unreachable, structure changes, or protected.
    Callers should always treat missing keys as fallback-to-Excel/ffill.
    """
    out: dict[str, Any] = {}
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
        )
    }

    try:
        r = API_SESSION.get(
            "https://www.cbe.org.eg/en/economic-research/statistics/inflation-rates",
            headers=headers,
            timeout=10,
        )
        if r.ok:
            text = re.sub(r"<[^>]+>", " ", r.text)
            text = re.sub(r"\s+", " ", text)
            m_head = re.search(r"Headline\s+Inflation[^0-9%-]{0,40}(-?\d+(?:\.\d+)?)\s*%", text, re.I)
            m_core = re.search(r"Core\s+Inflation[^0-9%-]{0,40}(-?\d+(?:\.\d+)?)\s*%", text, re.I)
            if m_head:
                out["headline_inflation_mom_annual_hint"] = float(m_head.group(1))
            if m_core:
                out["core_inflation_mom_annual_hint"] = float(m_core.group(1))
    except Exception:
        pass

    try:
        r = API_SESSION.get(
            "https://www.cbe.org.eg/en/monetary-policy/mpc-decisions",
            headers=headers,
            timeout=10,
        )
        if r.ok:
            text = re.sub(r"<[^>]+>", " ", r.text)
            text = re.sub(r"\s+", " ", text)
            m_dep = re.search(r"overnight\s+deposit\s+rate[^0-9]{0,30}(\d+(?:\.\d+)?)\s*%", text, re.I)
            m_lend = re.search(r"overnight\s+lending\s+rate[^0-9]{0,30}(\d+(?:\.\d+)?)\s*%", text, re.I)
            if m_dep and m_lend:
                out["cbe_deposit_rate"] = float(m_dep.group(1))
                out["cbe_lending_rate"] = float(m_lend.group(1))
    except Exception:
        pass

    return out


# ---------------------------------------------------------------------------
# Idempotent daily CSV stores (data/live/)
# ---------------------------------------------------------------------------
def upsert_daily_usd(
    rate: float,
    obs_date: str | date | None = None,
    source: str = "open.er-api",
    path: Path = DAILY_USD_PATH,
) -> pd.DataFrame:
    """Insert or update one daily USD/EGP observation in `data/live/daily_usd.csv`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dt_str = pd.Timestamp(obs_date or date.today()).strftime("%Y-%m-%d")

    new_row = pd.DataFrame(
        [{
            "date": dt_str,
            "usd_buy": round(float(rate), 4),
            "usd_sell": round(float(rate), 4),
            "source": source,
        }]
    )

    if path.exists():
        existing = pd.read_csv(path)
        combined = pd.concat([existing, new_row], ignore_index=True)
    else:
        combined = new_row

    combined["date"] = pd.to_datetime(combined["date"]).dt.strftime("%Y-%m-%d")
    combined = (
        combined.drop_duplicates(subset=["date"], keep="last")
        .sort_values("date")
        .reset_index(drop=True)[DAILY_USD_COLUMNS]
    )
    combined.to_csv(path, index=False, encoding="utf-8-sig")
    return combined


def upsert_daily_weather(
    weather_df: pd.DataFrame,
    path: Path = DAILY_WEATHER_PATH,
) -> pd.DataFrame:
    """Insert or update daily 4-region weather rows in `data/live/daily_weather_4regions.csv`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if weather_df.empty:
        if path.exists():
            return pd.read_csv(path)
        empty = pd.DataFrame(columns=DAILY_WEATHER_COLUMNS)
        empty.to_csv(path, index=False, encoding="utf-8-sig")
        return empty

    incoming = weather_df[DAILY_WEATHER_COLUMNS].copy()
    if path.exists():
        existing = pd.read_csv(path)
        combined = pd.concat([existing, incoming], ignore_index=True) if not existing.empty else incoming
    else:
        combined = incoming

    combined["time"] = pd.to_datetime(combined["time"]).dt.strftime("%Y-%m-%d")
    combined = (
        combined.drop_duplicates(subset=["time", "region"], keep="last")
        .sort_values(["time", "region"])
        .reset_index(drop=True)[DAILY_WEATHER_COLUMNS]
    )
    combined.to_csv(path, index=False, encoding="utf-8-sig")
    return combined


def get_live_collection_status(
    usd_path: Path = DAILY_USD_PATH,
    weather_path: Path = DAILY_WEATHER_PATH,
) -> dict[str, Any]:
    """Summarize daily records stored in `data/live/` for monitoring & UI display."""
    status: dict[str, Any] = {
        "usd_days": 0,
        "usd_latest_date": None,
        "usd_latest_rate": None,
        "weather_days": 0,
        "weather_latest_date": None,
    }
    if usd_path.exists():
        df_u = pd.read_csv(usd_path)
        if not df_u.empty:
            df_u = df_u.sort_values("date")
            status["usd_days"] = int(df_u["date"].nunique())
            status["usd_latest_date"] = str(df_u["date"].iloc[-1])
            status["usd_latest_rate"] = float(df_u["usd_sell"].iloc[-1])
    if weather_path.exists():
        df_w = pd.read_csv(weather_path)
        if not df_w.empty:
            df_w = df_w.sort_values("time")
            status["weather_days"] = int(df_w["time"].nunique())
            status["weather_latest_date"] = str(df_w["time"].iloc[-1])
    return status


# ---------------------------------------------------------------------------
# Streamlit cached wrappers (for UI pages — lazy-loaded so CLI stays clean)
# ---------------------------------------------------------------------------
def _in_streamlit_runtime() -> bool:
    try:
        from streamlit.runtime import exists
        return bool(exists())
    except Exception:
        return False


def get_current_usd(fallback_value: float) -> tuple[float, str]:
    """Fetch live USD/EGP rate; falls back to latest CSV value if API fails (outside cache)."""
    try:
        if _in_streamlit_runtime():
            import streamlit as st

            @st.cache_data(ttl=3600, show_spinner=False)
            def _cached_usd() -> float:
                return fetch_usd_egp_rate()

            return _cached_usd(), "Live API"
        return fetch_usd_egp_rate(), "Live API"
    except Exception:
        return float(fallback_value), "Historical Fallback (CSV)"


def get_region_forecast(lat: float, lon: float, fallback_temp: float) -> tuple[float, str]:
    """Fetch 14-day forecasted mean max temperature with validation."""
    try:
        if _in_streamlit_runtime():
            import streamlit as st

            @st.cache_data(ttl=10800, show_spinner=False)
            def _cached_wx(la: float, lo: float) -> dict[str, Any]:
                return fetch_region_forecast_raw(la, lo)

            data = _cached_wx(lat, lon)
        else:
            data = fetch_region_forecast_raw(lat, lon)
        temps = data["daily"]["temperature_2m_max"]
        if not isinstance(temps, list) or len(temps) == 0:
            raise ValueError("Weather API returned empty temperature data")
        temps = [float(temp) for temp in temps]
        if not all(-20 <= temp <= 60 for temp in temps):
            raise ValueError("Weather API returned invalid temperatures")
        return round(sum(temps) / len(temps), 2), "Live Forecast API"
    except Exception:
        return float(fallback_temp), "Historical Fallback (CSV)"
