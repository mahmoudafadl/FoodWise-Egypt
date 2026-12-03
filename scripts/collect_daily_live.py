"""Daily live data collector for FoodWise Egypt.

Run daily (manually or via GitHub Actions):
    python scripts/collect_daily_live.py

Stores idempotent daily observations in:
    data/live/daily_usd.csv
    data/live/daily_weather_4regions.csv
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path
import sys

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import live_api


def collect_daily(lookback_days: int = 14) -> None:
    today = date.today()

    # 1. Daily USD/EGP exchange rate
    try:
        usd_rate = live_api.fetch_usd_egp_rate()
        df_usd = live_api.upsert_daily_usd(usd_rate, obs_date=today, source="open.er-api")
        print(f"[USD] Saved {today.isoformat()}: {usd_rate:.4f} EGP (total days: {len(df_usd)})")
    except Exception as exc:
        print(f"[USD] Warning: failed to fetch live USD/EGP rate ({exc})")

    # 2. Daily 4-region weather (backfill from latest saved date - 2 days, or lookback_days)
    start_dt = today - timedelta(days=lookback_days)
    if live_api.DAILY_WEATHER_PATH.exists():
        existing_w = pd.read_csv(live_api.DAILY_WEATHER_PATH)
        if not existing_w.empty:
            last_saved = pd.to_datetime(existing_w["time"]).max().date()
            start_dt = min(start_dt, last_saved - timedelta(days=2))
    # Ensure late-November 2026 gap (after 2026-11-26 raw script) is covered if needed
    nov_gap_start = date(2026, 11, 27)
    if today >= nov_gap_start and start_dt > nov_gap_start and not live_api.DAILY_WEATHER_PATH.exists():
        start_dt = nov_gap_start

    try:
        w_df = live_api.fetch_4region_daily_weather(start_dt, today)
        saved_w = live_api.upsert_daily_weather(w_df)
        print(
            f"[Weather] Saved {start_dt.isoformat()} -> {today.isoformat()}: "
            f"{len(w_df)} fetched rows (total rows: {len(saved_w)})"
        )
    except Exception as exc:
        print(f"[Weather] Warning: failed to fetch 4-region weather ({exc})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect daily live USD/EGP and 4-region weather.")
    parser.add_argument("--lookback-days", type=int, default=14, help="Days of weather history to backfill.")
    args = parser.parse_args()
    collect_daily(lookback_days=args.lookback_days)


if __name__ == "__main__":
    main()
