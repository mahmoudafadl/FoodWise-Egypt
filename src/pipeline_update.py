"""Monthly aggregation, H2 2026 recursive backfill, and live forecast update pipeline.

Connects daily raw observations (`data/live/daily_usd.csv` and `data/live/daily_weather_4regions.csv`)
to the exact monthly schema expected by `src/features.py`, `models/foodwise_bundle.joblib`,
and `src/train_risk.py`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

try:
    from src import features as F
    from src import live_api
    from src import train_risk
except ImportError:
    import features as F
    import live_api
    import train_risk

ROOT_DIR = Path(__file__).resolve().parents[1]
OFFICIAL_CUTOFF_DATE = pd.Timestamp("2026-06-01")

REGION_SHORT_MAP = {
    "Greater_Cairo": "cairo",
    "West_Delta_Beheira": "beheira",
    "East_Delta_Sharqia": "sharqia",
    "Upper_Egypt_Minya": "minya",
}

MASTER_COLUMNS = [
    "filter_id", "filter_en", "filter_ar", "category_en", "category_ar",
    "date", "year", "month", "price",
    "usd_buy_mean", "usd_sell_mean", "usd_sell_end", "usd_volatility", "usd_mom_pct",
    "headline_inflation_mom", "core_inflation_mom", "regulated_inflation_mom", "veg_fruit_inflation_mom",
    "cbe_deposit_rate", "cbe_lending_rate",
    "cairo_temp_mean", "nat_agro_temp_mean", "nat_heatwave_days_avg",
    "nat_cold_days_avg", "nat_precip_total", "nat_temp_anomaly",
]

WEATHER_REGIONS_COLUMNS = [
    "year", "month", "region", "temp_mean", "temp_max", "temp_min",
    "precip_sum", "humidity_mean", "heatwave_days", "cold_days",
]


def load_bundle(root: Path = ROOT_DIR) -> dict[str, Any]:
    """Load the serialized forecasting pipeline bundle."""
    bundle_path = root / "models" / "foodwise_bundle.joblib"
    if not bundle_path.exists():
        bundle_path = root / "models" / "best_forecast_model.joblib"
    return joblib.load(bundle_path)


def historical_agro_norms(master_df: pd.DataFrame) -> dict[int, float]:
    """Compute per-calendar-month baseline mean agro temperature from official history."""
    base = master_df[master_df["date"] <= OFFICIAL_CUTOFF_DATE]
    if base.empty:
        base = master_df
    norms = (
        base[["date", "month", "nat_agro_temp_mean"]]
        .drop_duplicates("date")
        .groupby("month")["nat_agro_temp_mean"]
        .mean()
        .to_dict()
    )
    return {int(k): float(v) for k, v in norms.items()}


def aggregate_monthly_fx(
    daily_fx: pd.DataFrame,
    year: int,
    month: int,
    prev_usd_sell_end: float,
    date_col: str = "date",
    buy_col: str = "usd_buy",
    sell_col: str = "usd_sell",
) -> dict[str, float]:
    """Aggregate daily USD/EGP quotes into the exact monthly columns used in `master_food_dataset.csv`."""
    df = daily_fx.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df[buy_col] = pd.to_numeric(df[buy_col], errors="coerce")
    df[sell_col] = pd.to_numeric(df[sell_col], errors="coerce")
    df = df.dropna(subset=[date_col, sell_col]).sort_values(date_col)
    sub = df[(df[date_col].dt.year == year) & (df[date_col].dt.month == month)]

    if sub.empty:
        raise ValueError(f"No daily USD/EGP observations found for {year:04d}-{month:02d}")

    sell_end = float(sub[sell_col].iloc[-1])
    buy_vals = sub[buy_col].dropna()
    buy_mean = float(buy_vals.mean()) if not buy_vals.empty else sell_end
    sell_mean = float(sub[sell_col].mean())
    vol = float(sub[sell_col].std()) if len(sub) > 1 else 0.0
    if pd.isna(vol):
        vol = 0.0
    mom_pct = ((sell_end / float(prev_usd_sell_end)) - 1.0) * 100.0 if prev_usd_sell_end else 0.0

    return {
        "usd_buy_mean": round(buy_mean, 4),
        "usd_sell_mean": round(sell_mean, 4),
        "usd_sell_end": round(sell_end, 4),
        "usd_volatility": round(vol, 4),
        "usd_mom_pct": round(mom_pct, 4),
    }


def aggregate_monthly_weather(
    daily_weather: pd.DataFrame,
    year: int,
    month: int,
    agro_norms: dict[int, float] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Aggregate daily 4-region weather into national ML features + regional monthly rows."""
    df = daily_weather.copy()
    df["time"] = pd.to_datetime(df["time"])
    sub = df[(df["time"].dt.year == year) & (df["time"].dt.month == month)].copy()
    if sub.empty:
        raise ValueError(f"No daily weather observations found for {year:04d}-{month:02d}")

    sub["year"] = year
    sub["month"] = month
    sub["is_heatwave_day"] = (sub["temperature_2m_max"] >= 35.0).astype(int)
    sub["is_cold_day"] = (sub["temperature_2m_min"] <= 7.0).astype(int)

    w_regions = (
        sub.groupby(["year", "month", "region"], as_index=False)
        .agg(
            temp_mean=("temperature_2m_mean", "mean"),
            temp_max=("temperature_2m_max", "max"),
            temp_min=("temperature_2m_min", "min"),
            precip_sum=("precipitation_sum", "sum"),
            humidity_mean=("relative_humidity_2m_mean", "mean"),
            heatwave_days=("is_heatwave_day", "sum"),
            cold_days=("is_cold_day", "sum"),
        )
        .round(2)
    )

    missing_regions = set(REGION_SHORT_MAP) - set(w_regions["region"])
    if missing_regions:
        raise ValueError(
            f"Missing daily weather for region(s) {sorted(missing_regions)} in {year:04d}-{month:02d}"
        )

    w_regions["reg_short"] = w_regions["region"].map(REGION_SHORT_MAP)
    by_reg = w_regions.set_index("reg_short")

    nat_agro = float(by_reg.loc[["beheira", "sharqia", "minya"], "temp_mean"].mean())
    nat_heat = float(by_reg.loc[["cairo", "beheira", "sharqia", "minya"], "heatwave_days"].mean())
    nat_cold = float(by_reg.loc[["beheira", "sharqia", "minya"], "cold_days"].mean())
    nat_precip = float(by_reg.loc[["cairo", "beheira", "sharqia", "minya"], "precip_sum"].sum())
    norm_val = agro_norms.get(month, nat_agro) if agro_norms else nat_agro

    w_ml = {
        "cairo_temp_mean": round(float(by_reg.loc["cairo", "temp_mean"]), 2),
        "nat_agro_temp_mean": round(nat_agro, 2),
        "nat_heatwave_days_avg": round(nat_heat, 2),
        "nat_cold_days_avg": round(nat_cold, 2),
        "nat_precip_total": round(nat_precip, 2),
        "nat_temp_anomaly": round(nat_agro - norm_val, 2),
    }
    return w_ml, w_regions[WEATHER_REGIONS_COLUMNS].sort_values("region").reset_index(drop=True)


def forecast_next_month_from_master(
    master_df: pd.DataFrame,
    bundle: dict[str, Any],
) -> pd.DataFrame:
    """Run the full feature engineering -> selection -> model pipeline for the month after `master_df.date.max()`."""
    inference = F.build_features(master_df, is_inference=True, categories=bundle["categories"])
    latest = F.latest_inference_rows(inference).reset_index(drop=True)
    pipeline = bundle["pipelines"][bundle["best_model"]]
    pred_mom = pipeline.predict(latest[bundle["features"]])

    out = latest[["filter_id", "filter_en", "category_en", "date", "price"]].rename(
        columns={"date": "last_data_month"}
    )
    out["pred_mom_pct"] = pred_mom
    out["pred_price"] = np.round(F.predicted_price(out["price"], pred_mom), 2)
    return out


def append_month_to_master(
    master_df: pd.DataFrame,
    weather_regions_df: pd.DataFrame,
    target_date: pd.Timestamp,
    macro_values: dict[str, float],
    w_ml_values: dict[str, float],
    w_regions_rows: pd.DataFrame,
    bundle: dict[str, Any],
    price_override: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Append (or replace) `target_date` in `master_df` and `weather_regions_df`.

    When `price_override` is None, predicts `target_date` prices from `master_df` ending at
    `target_date - 1 month` using the trained forecasting bundle.
    """
    target_date = pd.Timestamp(target_date).replace(day=1)
    prev_date = target_date - pd.DateOffset(months=1)

    history = master_df[master_df["date"] < target_date].copy()
    if history.empty or history["date"].max() != prev_date:
        raise ValueError(
            f"Cannot build {target_date.strftime('%Y-%m')}: expected prior month {prev_date.strftime('%Y-%m')}, "
            f"found {history['date'].max().strftime('%Y-%m') if not history.empty else 'none'}."
        )

    items_meta = (
        history[history["date"] == prev_date][
            ["filter_id", "filter_en", "filter_ar", "category_en", "category_ar"]
        ]
        .drop_duplicates("filter_id")
        .sort_values("filter_id")
        .reset_index(drop=True)
    )

    if price_override is not None:
        p_map = price_override.set_index("filter_id")["price"].to_dict()
        items_meta["price"] = items_meta["filter_id"].map(p_map).astype(float).round(2)
    else:
        fc = forecast_next_month_from_master(history, bundle)
        p_map = fc.set_index("filter_id")["pred_price"].to_dict()
        items_meta["price"] = items_meta["filter_id"].map(p_map).astype(float).round(2)

    if items_meta["price"].isna().any():
        raise ValueError(f"Missing price values for some commodities at {target_date.strftime('%Y-%m')}")

    new_rows = items_meta.copy()
    new_rows["date"] = target_date
    new_rows["year"] = int(target_date.year)
    new_rows["month"] = int(target_date.month)

    for col, val in {**macro_values, **w_ml_values}.items():
        new_rows[col] = float(val)

    new_rows = new_rows[MASTER_COLUMNS]
    updated_master = (
        pd.concat([history, master_df[master_df["date"] > target_date], new_rows], ignore_index=True)
        .sort_values(["filter_id", "date"])
        .reset_index(drop=True)
    )

    keep_weather = weather_regions_df[
        ~((weather_regions_df["year"] == target_date.year) & (weather_regions_df["month"] == target_date.month))
    ]
    updated_weather = (
        pd.concat([keep_weather, w_regions_rows[WEATHER_REGIONS_COLUMNS]], ignore_index=True)
        .sort_values(["year", "month", "region"])
        .reset_index(drop=True)
    )
    return updated_master, updated_weather


def _load_h2_macro_sources(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read H2 2026 raw FX, inflation, interest rates, and daily weather (+ live backfill if present)."""
    h2_raw = root / "data" / "months 7 to 12 - 2026" / "raw"

    fx = pd.read_excel(h2_raw / "Exchange Rates Historical.xlsx", sheet_name="Exchange Rates", header=1)
    fx["Date"] = pd.to_datetime(fx["Date"], errors="coerce")
    fx = fx.dropna(subset=["Date"]).rename(columns={"Date": "date", "Buy": "usd_buy", "Sell": "usd_sell"})

    inf = pd.read_excel(h2_raw / "Inflations Historical.xlsx", sheet_name="Inflation Rates", header=1)
    inf = inf.dropna(subset=["Headline (m/m)"]).copy()
    inf["date_parsed"] = pd.to_datetime(inf["Date"].astype(str).str.strip(), format="%b %Y", errors="coerce")
    inf = inf.dropna(subset=["date_parsed"]).copy()
    inf["year"] = inf["date_parsed"].dt.year
    inf["month"] = inf["date_parsed"].dt.month
    inf_map = {
        "Headline (m/m)": "headline_inflation_mom",
        "Core (m/m)": "core_inflation_mom",
        "Regulated Items (m/m)": "regulated_inflation_mom",
        "Fruits and Vegetables (m/m)": "veg_fruit_inflation_mom",
    }
    for raw_c, clean_c in inf_map.items():
        inf[clean_c] = pd.to_numeric(
            inf[raw_c].astype(str).str.replace("%", "", regex=False).str.strip(), errors="coerce"
        )
    inf = inf[["year", "month"] + list(inf_map.values())].sort_values(["year", "month"])

    rate = pd.read_excel(
        h2_raw / "Overnight deposit and lending rate.xlsx",
        sheet_name="Overnight deposit and lending r",
        header=1,
    )
    rate["Date"] = pd.to_datetime(rate["Date"].astype(str).str.strip(), errors="coerce")
    rate = rate.dropna(subset=["Date"]).sort_values("Date")
    for c in ["Overnight Deposit Rate", "Overnight Lending Rate"]:
        rate[c] = pd.to_numeric(rate[c].astype(str).str.replace("%", "", regex=False).str.strip(), errors="coerce")
    rate["year"] = rate["Date"].dt.year
    rate["month"] = rate["Date"].dt.month
    rate = (
        rate.groupby(["year", "month"], as_index=False)
        .last()[["year", "month", "Overnight Deposit Rate", "Overnight Lending Rate"]]
        .rename(
            columns={
                "Overnight Deposit Rate": "cbe_deposit_rate",
                "Overnight Lending Rate": "cbe_lending_rate",
            }
        )
    )

    w_h2 = pd.read_csv(h2_raw / "egypt_weather_4regions_07-12_2026.csv")
    live_w_path = root / "data" / "live" / "daily_weather_4regions.csv"
    if live_w_path.exists():
        w_live = pd.read_csv(live_w_path)
        w_h2 = pd.concat([w_h2, w_live], ignore_index=True)
        w_h2["time"] = pd.to_datetime(w_h2["time"]).dt.strftime("%Y-%m-%d")
        w_h2 = w_h2.drop_duplicates(subset=["time", "region"], keep="last")

    return fx, inf, rate, w_h2


def save_outputs_and_rebuild_risk(
    master_df: pd.DataFrame,
    weather_regions_df: pd.DataFrame,
    bundle: dict[str, Any],
    root: Path = ROOT_DIR,
) -> dict[str, Any]:
    """Persist processed CSVs, update `models/latest_forecast.csv`, and run `src/train_risk.py`."""
    master_out = master_df.copy()
    master_out["date"] = pd.to_datetime(master_out["date"]).dt.strftime("%Y-%m-%d")
    master_out.to_csv(root / "data" / "processed" / "master_food_dataset.csv", index=False, encoding="utf-8-sig")

    weather_regions_df.to_csv(
        root / "data" / "processed" / "weather_regions_monthly.csv", index=False, encoding="utf-8-sig"
    )

    fc = forecast_next_month_from_master(master_df, bundle)
    latest_fc = fc[["filter_en", "category_en", "last_data_month", "price", "pred_mom_pct", "pred_price"]].copy()
    latest_fc["last_data_month"] = pd.to_datetime(latest_fc["last_data_month"]).dt.strftime("%Y-%m-%d")
    latest_fc.to_csv(root / "models" / "latest_forecast.csv", index=False)

    return train_risk.run_all(root=root, save=True)


def backfill_h2_2026(
    root: Path = ROOT_DIR,
    end_month: str = "2026-11",
    fetch_missing_weather: bool = True,
) -> dict[str, Any]:
    """
    Reconstruct months 2026-07 through `end_month` (default 2026-11) recursively from June 2026.

    - Preserves official CAPMAS/CBE history up to 2026-06-01 untouched.
    - Fixes July 2026 `usd_mom_pct` against June 2026 close (`52.056`) and computes true
      `nat_temp_anomaly` against 2015-2026 historical monthly norms.
    - Optionally fetches missing late-November daily weather (Nov 27-30) from Open-Meteo.
    - Rebuilds `latest_forecast.csv`, `risk_summary.csv`, `alerts.csv`, and `risk_config.json`.
    """
    master_path = root / "data" / "processed" / "master_food_dataset.csv"
    weather_path = root / "data" / "processed" / "weather_regions_monthly.csv"

    master = pd.read_csv(master_path, encoding="utf-8-sig")
    master["date"] = pd.to_datetime(master["date"])
    master = master[master["date"] <= OFFICIAL_CUTOFF_DATE].sort_values(["filter_id", "date"]).reset_index(drop=True)

    weather_reg = pd.read_csv(weather_path, encoding="utf-8-sig")
    weather_reg = weather_reg[
        (weather_reg["year"] < 2026) | ((weather_reg["year"] == 2026) & (weather_reg["month"] <= 6))
    ].reset_index(drop=True)

    if fetch_missing_weather:
        try:
            end_dt = pd.Timestamp(f"{end_month}-01") + pd.offsets.MonthEnd(0)
            fetched = live_api.fetch_4region_daily_weather("2026-11-27", min(end_dt.date(), pd.Timestamp.today().date()))
            if not fetched.empty:
                live_api.upsert_daily_weather(fetched, path=root / "data" / "live" / "daily_weather_4regions.csv")
        except Exception:
            pass

    fx_df, inf_df, rate_df, weather_daily = _load_h2_macro_sources(root)
    norms = historical_agro_norms(master)
    bundle = load_bundle(root)

    target_months = pd.date_range("2026-07-01", f"{end_month}-01", freq="MS")
    for target_dt in target_months:
        yr, mo = int(target_dt.year), int(target_dt.month)
        prev_dt = target_dt - pd.DateOffset(months=1)
        prev_row = master[master["date"] == prev_dt].iloc[0]

        fx_vals = aggregate_monthly_fx(fx_df, yr, mo, prev_usd_sell_end=float(prev_row["usd_sell_end"]))
        w_ml_vals, w_reg_rows = aggregate_monthly_weather(weather_daily, yr, mo, agro_norms=norms)

        inf_match = inf_df[(inf_df["year"] == yr) & (inf_df["month"] == mo)]
        if not inf_match.empty:
            r_inf = inf_match.iloc[0]
            inf_vals = {
                "headline_inflation_mom": round(float(r_inf["headline_inflation_mom"]), 3),
                "core_inflation_mom": round(float(r_inf["core_inflation_mom"]), 3),
                "regulated_inflation_mom": round(float(r_inf["regulated_inflation_mom"]), 3),
                "veg_fruit_inflation_mom": round(float(r_inf["veg_fruit_inflation_mom"]), 3),
            }
        else:
            # Official CAPMAS/CBE monthly inflation for Nov is released Dec 9-10; carry latest verified MoM%
            inf_vals = {
                "headline_inflation_mom": float(prev_row["headline_inflation_mom"]),
                "core_inflation_mom": float(prev_row["core_inflation_mom"]),
                "regulated_inflation_mom": float(prev_row["regulated_inflation_mom"]),
                "veg_fruit_inflation_mom": float(prev_row["veg_fruit_inflation_mom"]),
            }

        rate_match = rate_df[(rate_df["year"] == yr) & (rate_df["month"] == mo)]
        if not rate_match.empty:
            r_rate = rate_match.iloc[0]
            rate_vals = {
                "cbe_deposit_rate": float(r_rate["cbe_deposit_rate"]),
                "cbe_lending_rate": float(r_rate["cbe_lending_rate"]),
            }
        else:
            # In H2 raw, CBE MPC rate was 20/21 from Jul onward
            latest_rate = rate_df.sort_values(["year", "month"]).iloc[-1] if not rate_df.empty else prev_row
            rate_vals = {
                "cbe_deposit_rate": float(latest_rate["cbe_deposit_rate"]),
                "cbe_lending_rate": float(latest_rate["cbe_lending_rate"]),
            }

        macro_vals = {**fx_vals, **inf_vals, **rate_vals}
        master, weather_reg = append_month_to_master(
            master, weather_reg, target_dt, macro_vals, w_ml_vals, w_reg_rows, bundle
        )

    return save_outputs_and_rebuild_risk(master, weather_reg, bundle, root=root)


def run_monthly_update(
    target_month: str | None = None,
    root: Path = ROOT_DIR,
    prices_csv: Path | None = None,
    try_cbe_scrape: bool = True,
    macro_overrides: dict[str, float] | None = None,
) -> dict[str, Any]:
    """
    Aggregate daily live observations for `target_month` (YYYY-MM), update master dataset,
    predict next month via the feature -> selection -> pipeline -> model flow, and update risk files.
    """
    master_path = root / "data" / "processed" / "master_food_dataset.csv"
    weather_path = root / "data" / "processed" / "weather_regions_monthly.csv"

    master = pd.read_csv(master_path, encoding="utf-8-sig")
    master["date"] = pd.to_datetime(master["date"])
    master = master.sort_values(["filter_id", "date"]).reset_index(drop=True)
    weather_reg = pd.read_csv(weather_path, encoding="utf-8-sig")

    last_date = master["date"].max()
    target_dt = pd.Timestamp(f"{target_month}-01") if target_month else (last_date + pd.DateOffset(months=1))
    yr, mo = int(target_dt.year), int(target_dt.month)

    prev_dt = target_dt - pd.DateOffset(months=1)
    prev_rows = master[master["date"] == prev_dt]
    if prev_rows.empty:
        raise ValueError(
            f"Cannot process {target_dt.strftime('%Y-%m')}: prior month {prev_dt.strftime('%Y-%m')} is missing "
            f"(latest in master is {last_date.strftime('%Y-%m')}). Run H2 backfill first."
        )
    prev_row = prev_rows.iloc[0]

    daily_usd_path = root / "data" / "live" / "daily_usd.csv"
    daily_weather_path = root / "data" / "live" / "daily_weather_4regions.csv"
    if not daily_usd_path.exists() or not daily_weather_path.exists():
        raise FileNotFoundError("Missing data/live/daily_usd.csv or daily_weather_4regions.csv. Run daily collector first.")

    daily_fx = pd.read_csv(daily_usd_path)
    daily_weather = pd.read_csv(daily_weather_path)

    fx_vals = aggregate_monthly_fx(daily_fx, yr, mo, prev_usd_sell_end=float(prev_row["usd_sell_end"]))
    norms = historical_agro_norms(master)
    w_ml_vals, w_reg_rows = aggregate_monthly_weather(daily_weather, yr, mo, agro_norms=norms)

    # Inflation & policy rates: carry forward safely, update MPC rates from CBE if reachable, apply explicit overrides
    macro_vals: dict[str, float] = {
        **fx_vals,
        "headline_inflation_mom": float(prev_row["headline_inflation_mom"]),
        "core_inflation_mom": float(prev_row["core_inflation_mom"]),
        "regulated_inflation_mom": float(prev_row["regulated_inflation_mom"]),
        "veg_fruit_inflation_mom": float(prev_row["veg_fruit_inflation_mom"]),
        "cbe_deposit_rate": float(prev_row["cbe_deposit_rate"]),
        "cbe_lending_rate": float(prev_row["cbe_lending_rate"]),
    }

    if try_cbe_scrape:
        cbe = live_api.fetch_cbe_macro_latest()
        for k in ("cbe_deposit_rate", "cbe_lending_rate"):
            if k in cbe:
                macro_vals[k] = float(cbe[k])

    if macro_overrides:
        for k, v in macro_overrides.items():
            if v is not None and k in macro_vals:
                macro_vals[k] = float(v)

    price_override = None
    if prices_csv is not None:
        p_df = pd.read_csv(prices_csv)
        if "date" in p_df.columns:
            p_df["date"] = pd.to_datetime(p_df["date"])
            p_df = p_df[p_df["date"] == target_dt]
        price_override = p_df[["filter_id", "price"]]

    bundle = load_bundle(root)
    master, weather_reg = append_month_to_master(
        master, weather_reg, target_dt, macro_vals, w_ml_vals, w_reg_rows, bundle, price_override=price_override
    )
    return save_outputs_and_rebuild_risk(master, weather_reg, bundle, root=root)
