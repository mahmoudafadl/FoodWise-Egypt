"""Live external API connectors (Exchange Rate & Open-Meteo Forecast) with caching and fallback."""
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import streamlit as st

def create_api_session():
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

    return session


API_SESSION = create_api_session()


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_live_usd_api() -> float:
    url = "https://open.er-api.com/v6/latest/USD"

    resp = API_SESSION.get(url, timeout=5)
    resp.raise_for_status()

    data = resp.json()

    if data.get("result") != "success":
        raise ValueError("Exchange Rate API returned an unsuccessful response")

    rate = float(data["rates"]["EGP"])

    if not 1 <= rate <= 200:
        raise ValueError(f"Invalid USD/EGP exchange rate: {rate}")

    return rate



def get_current_usd(fallback_value: float) -> tuple[float, str]:
    """Fetch live USD/EGP rate; falls back to latest CSV value if API fails (outside cache)."""
    try:
        return _fetch_live_usd_api(), "Live API"
    except Exception:
        return float(fallback_value), "Historical Fallback (CSV)"


@st.cache_data(ttl=10800, show_spinner=False)
def _fetch_weather_forecast_api(lat: float, lon: float) -> dict:
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&forecast_days=14&timezone=Africa%2FCairo"
    )
    resp = API_SESSION.get(url, timeout=5)
    resp.raise_for_status()
    return resp.json()



def get_region_forecast(lat: float, lon: float, fallback_temp: float) -> tuple[float, str]:
    """Fetch 14-day forecasted mean max temperature with validation."""
    try:
        data = _fetch_weather_forecast_api(lat, lon)

        temps = data["daily"]["temperature_2m_max"]

        if not isinstance(temps, list) or len(temps) == 0:
            raise ValueError("Weather API returned empty temperature data")

        temps = [float(temp) for temp in temps]

        if not all(-20 <= temp <= 60 for temp in temps):
            raise ValueError("Weather API returned invalid temperatures")

        avg_temp = round(sum(temps) / len(temps), 2)

        return avg_temp, "Live Forecast API"

    except Exception:
        return float(fallback_temp), "Historical Fallback (CSV)"
