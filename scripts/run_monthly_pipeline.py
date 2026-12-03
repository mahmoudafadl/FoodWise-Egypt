"""Run monthly aggregation, feature engineering, forecasting, and risk rebuild.

Examples:
    # 1. Backfill missing months 2026-07 .. 2026-11 recursively from June 2026 (forecasts Dec 2026):
    python scripts/run_monthly_pipeline.py --backfill-h2

    # 2. Close a completed month from data/live/ daily files (e.g. 2026-12 -> forecasts Jan 2027):
    python scripts/run_monthly_pipeline.py --month 2026-12

    # 3. Close a month with explicit CAPMAS inflation or official price CSV:
    python scripts/run_monthly_pipeline.py --month 2026-12 --headline-inf 1.1 --prices-csv path/to/prices.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import pipeline_update


def main() -> None:
    parser = argparse.ArgumentParser(description="FoodWise Egypt monthly update and forecast pipeline.")
    parser.add_argument(
        "--backfill-h2",
        action="store_true",
        help="Reconstruct 2026-07 through --end-month recursively and forecast the next month.",
    )
    parser.add_argument(
        "--end-month",
        default="2026-11",
        help="Last month to reconstruct during --backfill-h2 (default: 2026-11).",
    )
    parser.add_argument(
        "--no-fetch-weather",
        action="store_true",
        help="Skip fetching missing late-Nov weather from Open-Meteo during --backfill-h2.",
    )
    parser.add_argument(
        "--month",
        default=None,
        help="Target month (YYYY-MM) to aggregate from data/live/. Defaults to next month after master max.",
    )
    parser.add_argument("--prices-csv", type=Path, default=None, help="Optional CAPMAS prices CSV (filter_id, price).")
    parser.add_argument("--headline-inf", type=float, default=None, help="Optional Headline MoM inflation override (%).")
    parser.add_argument("--core-inf", type=float, default=None, help="Optional Core MoM inflation override (%).")
    parser.add_argument("--no-cbe-scrape", action="store_true", help="Skip best-effort CBE scraping.")
    args = parser.parse_args()

    if args.backfill_h2:
        out = pipeline_update.backfill_h2_2026(
            root=ROOT_DIR,
            end_month=args.end_month,
            fetch_missing_weather=not args.no_fetch_weather,
        )
    else:
        overrides = {}
        if args.headline_inf is not None:
            overrides["headline_inflation_mom"] = args.headline_inf
        if args.core_inf is not None:
            overrides["core_inflation_mom"] = args.core_inf
        out = pipeline_update.run_monthly_update(
            target_month=args.month,
            root=ROOT_DIR,
            prices_csv=args.prices_csv,
            try_cbe_scrape=not args.no_cbe_scrape,
            macro_overrides=overrides or None,
        )

    summary = out["risk_summary"]
    fc_month = summary["forecast_month"].iloc[0].date()
    counts = summary["risk_level"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0).astype(int).to_dict()
    print(f"Pipeline updated successfully! Forecast month: {fc_month} | Risk distribution: {counts}")


if __name__ == "__main__":
    main()
