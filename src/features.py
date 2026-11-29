"""Feature engineering for FoodWise-Egypt (training AND live inference).

This module is the single source of truth for features. It is a direct port of
`02_feature_engineering.ipynb` / `03_feature_selection.ipynb` (v2) and is covered by
`test_features.py` (look-ahead / truncation test, seasonality, Hijri flags, ...).

Typical usage
-------------
Training::

    feats = build_features(master_df)                      # all history, with target
    train = training_frame(feats)                          # >= 2016-02, valid target
    X, y = train[SELECTED_FEATURES], train["target_mom_pct"]

Live inference (needs the FULL history up to the latest month, not just one row)::

    feats = build_features(master_df, is_inference=True, categories=saved_categories)
    latest = latest_inference_rows(feats)                  # raises if any NaN remains
    pred_mom = model.predict(latest[SELECTED_FEATURES])
    latest["pred_price"] = predicted_price(latest["price"], pred_mom)

`SELECTED_FEATURES` is read from `selected_features.json` (written by
`03_feature_selection.ipynb`) when that file sits next to this module.
Persist `fit_categories(train_df)` together with the model and pass it back at inference
so `item_code` has identical category levels in training and serving.
"""
from __future__ import annotations

import calendar
import json
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

try:                                   # maintained fork
    from hijridate import Gregorian
except ImportError:                    # pragma: no cover - deprecated package, same API
    from hijri_converter import Gregorian

# --------------------------------------------------------------------------- config
FIRST_MODELING_DATE = pd.Timestamp("2016-02-01")   # all 12m lags + prior-year seasonality exist
META_COLUMNS = ["date", "filter_id", "filter_en", "category_en", "price"]
CATEGORICAL_FEATURES = ("item_code", "category_code")
TARGET = "target_mom_pct"

_DEFAULT_SELECTED = [
    "mom_lag1", "mom_lag3", "mom_lag12", "mom_roll_mean3", "mom_roll_std6",
    "item_code", "month_sin", "month_cos",
    "nat_agro_temp_mean", "nat_heatwave_days_avg", "nat_cold_days_avg",
    "headline_inf_lag1", "seas_cur", "seas_next", "usd_mom_pct",
]


def load_selected_features(path: str | Path | None = None) -> list[str]:
    """Selected feature list from selected_features.json (falls back to the v2 default)."""
    p = Path(path) if path else Path(__file__).with_name("selected_features.json")
    if p.exists():
        return list(json.loads(p.read_text())["selected_features"])
    return list(_DEFAULT_SELECTED)


SELECTED_FEATURES = load_selected_features()


def get_selected_features() -> list[str]:
    return list(SELECTED_FEATURES)


# --------------------------------------------------------------------------- calendar
@lru_cache(maxsize=None)
def compute_hijri_month_flags(year: int, month: int) -> dict:
    """Exact Hijri overlap flags for a Gregorian (year, month): scans EVERY day of the month."""
    ramadan_days = shaban_days = eid_fitr = eid_adha = 0
    for day in range(1, calendar.monthrange(year, month)[1] + 1):
        h = Gregorian(year, month, day).to_hijri()
        if h.month == 9:
            ramadan_days += 1
        elif h.month == 8:
            shaban_days += 1
        elif h.month == 10 and h.day <= 4:
            eid_fitr = 1
        elif h.month == 12 and 5 <= h.day <= 14:       # Eid al-Adha + the shopping days before it
            eid_adha = 1
    return {
        "ramadan_days": ramadan_days,
        "is_ramadan": int(ramadan_days >= 10),
        "is_pre_ramadan": int(shaban_days >= 10),
        "is_eid_fitr": eid_fitr,
        "is_eid_adha": eid_adha,
    }


def build_calendar_table(dates: pd.Series) -> pd.DataFrame:
    """Cyclical + Hijri flags for the current month (t) and the target month (t+1)."""
    rows = []
    for dt in sorted(pd.to_datetime(pd.Series(dates).unique())):
        cur = compute_hijri_month_flags(int(dt.year), int(dt.month))
        nxt_dt = dt + pd.DateOffset(months=1)
        nxt = compute_hijri_month_flags(int(nxt_dt.year), int(nxt_dt.month))
        rows.append({
            "date": dt,
            "month_sin": float(np.sin(2 * np.pi * dt.month / 12.0)),
            "month_cos": float(np.cos(2 * np.pi * dt.month / 12.0)),
            "target_month_sin": float(np.sin(2 * np.pi * nxt_dt.month / 12.0)),
            "target_month_cos": float(np.cos(2 * np.pi * nxt_dt.month / 12.0)),
            "is_ramadan_now": cur["is_ramadan"],
            "ramadan_days_next": nxt["ramadan_days"],
            "is_ramadan_next": nxt["is_ramadan"],
            "is_pre_ramadan_next": nxt["is_pre_ramadan"],
            "is_eid_fitr_next": nxt["is_eid_fitr"],
            "is_eid_adha_next": nxt["is_eid_adha"],
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- seasonality
def _compute_past_seasonality(data: pd.DataFrame) -> pd.DataFrame:
    """Leakage-free item-month seasonality (mean and median of clipped MoM%) from STRICTLY PRIOR years.

    seas_cur  : same calendar month as the row, years < row.year
    seas_next : the target month (t+1), years < target year. Non-null on the latest month, so live
                inference works without any shift(-1) boundary NaN.
    """
    work = data[["filter_id", "year", "month", "mom_clip"]]
    ym = (work.groupby(["filter_id", "month", "year"], as_index=False)["mom_clip"].mean()
          .sort_values(["filter_id", "month", "year"]))
    grp = ym.groupby(["filter_id", "month"])["mom_clip"]
    ym["seas_prior"] = grp.transform(lambda s: s.shift(1).expanding().mean())
    ym["seas_prior_med"] = grp.transform(lambda s: s.shift(1).expanding().median())

    out = data.merge(
        ym[["filter_id", "year", "month", "seas_prior", "seas_prior_med"]].rename(
            columns={"seas_prior": "seas_cur", "seas_prior_med": "seas_cur_med"}),
        on=["filter_id", "year", "month"], how="left")

    out["_nxt_year"] = np.where(out["month"] == 12, out["year"] + 1, out["year"])
    out["_nxt_month"] = np.where(out["month"] == 12, 1, out["month"] + 1)
    ym["cum_mean_incl"] = grp.transform(lambda s: s.expanding().mean())
    ym["cum_med_incl"] = grp.transform(lambda s: s.expanding().median())
    ym["_nxt_year"] = ym["year"] + 1
    nxt = ym[["filter_id", "_nxt_year", "month", "cum_mean_incl", "cum_med_incl"]].rename(
        columns={"month": "_nxt_month", "cum_mean_incl": "seas_next", "cum_med_incl": "seas_next_med"})
    out = out.merge(nxt, on=["filter_id", "_nxt_year", "_nxt_month"], how="left")
    return out.drop(columns=["_nxt_year", "_nxt_month"])


# --------------------------------------------------------------------------- core
def engineer_features(df: pd.DataFrame, with_target: bool = True) -> pd.DataFrame:
    """Full candidate feature pool (identical to notebook 02/03). Strictly backward-looking.

    Required columns: date, filter_id, price. Macro / weather / category columns are optional:
    each derived feature is created only if its source column is present.
    """
    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data["year"] = data["date"].dt.year
    data["month"] = data["date"].dt.month
    data = data.sort_values(["filter_id", "date"]).reset_index(drop=True)
    g = data.groupby("filter_id")

    # own price momentum
    data["mom_pct"] = g["price"].pct_change() * 100.0
    data["mom_lag1"] = data["mom_pct"]                    # MoM% observed at t   (t-1 -> t)
    data["mom_lag2"] = g["mom_pct"].shift(1)              # MoM% at t-1          (t-2 -> t-1)
    data["mom_lag3"] = g["mom_pct"].shift(3)              # MoM% at t-3
    data["mom_lag12"] = g["mom_pct"].shift(12)            # MoM% at t-12
    data["yoy_pct"] = g["price"].pct_change(12) * 100.0   # 12-month cumulative change
    data["mom_roll_mean3"] = g["mom_pct"].transform(lambda s: s.rolling(3).mean())
    data["mom_roll_std3"] = g["mom_pct"].transform(lambda s: s.rolling(3).std())
    data["mom_roll_std6"] = g["mom_pct"].transform(lambda s: s.rolling(6).std())
    ma3 = g["price"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    data["price_ratio_ma3"] = (data["price"] / ma3 - 1.0) * 100.0
    data["log_price"] = np.log1p(data["price"])

    # item-specific seasonality
    data["mom_clip"] = data["mom_pct"].clip(-30.0, 30.0)
    data = _compute_past_seasonality(data)
    data = data.drop(columns=["mom_clip"])

    # macro pass-through lags (only if the source column exists)
    g = data.groupby("filter_id")
    if "usd_mom_pct" in data:
        data["usd_mom_lag1"] = g["usd_mom_pct"].shift(1)
    if "usd_sell_end" in data:
        data["usd_roll_3m_pct"] = g["usd_sell_end"].pct_change(3) * 100.0
    if "headline_inflation_mom" in data:
        data["headline_inf_lag1"] = g["headline_inflation_mom"].shift(1)
        data["headline_inf_roll3"] = g["headline_inflation_mom"].transform(lambda s: s.rolling(3).mean())
    if "regulated_inflation_mom" in data:
        data["regulated_inf_lag1"] = g["regulated_inflation_mom"].shift(1)
    if "nat_temp_anomaly" in data:
        data["nat_temp_anomaly_lag1"] = g["nat_temp_anomaly"].shift(1)
    if "nat_heatwave_days_avg" in data:
        data["nat_heatwave_lag1"] = g["nat_heatwave_days_avg"].shift(1)

    # calendar
    data = data.merge(build_calendar_table(data["date"]), on="date", how="left")
    if "category_en" in data:
        data["is_perishable"] = (data["category_en"] == "Vegetables & Fruits").astype(int)

    if with_target:
        data[TARGET] = data.groupby("filter_id")["mom_pct"].shift(-1)
    return data


# --------------------------------------------------------------------------- categories
def fit_categories(df: pd.DataFrame) -> dict[str, list]:
    """Category levels to persist with the model (use the TRAINING data)."""
    out = {"item_code": sorted(df["filter_id"].unique().tolist())}
    if "category_en" in df:
        out["category_code"] = sorted(df["category_en"].unique().tolist())
    return out


def build_features(
    df: pd.DataFrame,
    is_inference: bool = False,
    selected: Sequence[str] | None = None,
    categories: dict[str, list] | None = None,
    keep_meta: bool = True,
) -> pd.DataFrame:
    """Engineer features for `df` (the FULL history of every commodity, sorted or not).

    Returns identifier columns (date, filter_id, ...) + the selected features
    (+ `target_mom_pct` when `is_inference=False`). All rows are returned: use `training_frame` /
    `latest_inference_rows` to pick the rows you need. History is required because lags, rolling
    statistics and seasonality look backwards.
    """
    selected = list(selected) if selected is not None else list(SELECTED_FEATURES)
    data = engineer_features(df, with_target=not is_inference)
    cats = categories or fit_categories(data)
    if "item_code" in selected:
        data["item_code"] = pd.Categorical(data["filter_id"], categories=cats["item_code"])
    if "category_code" in selected:
        data["category_code"] = pd.Categorical(data["category_en"], categories=cats["category_code"])

    missing = [c for c in selected if c not in data.columns]
    if missing:
        raise KeyError(f"Selected features not available (missing source columns?): {missing}")

    cols = ([c for c in META_COLUMNS if c in data.columns] if keep_meta else []) + selected
    if not is_inference:
        cols.append(TARGET)
    return data[list(dict.fromkeys(cols))]


def training_frame(feats: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for training: date >= 2016-02 and a valid target."""
    return feats[feats["date"] >= FIRST_MODELING_DATE].dropna(subset=[TARGET]).copy()


def latest_inference_rows(feats: pd.DataFrame, selected: Sequence[str] | None = None) -> pd.DataFrame:
    """Rows of the most recent month (one per commodity). Raises if any selected feature is NaN."""
    selected = list(selected) if selected is not None else list(SELECTED_FEATURES)
    latest = feats[feats["date"] == feats["date"].max()].copy()
    bad = latest[selected].isna().sum()
    bad = bad[bad > 0]
    if len(bad):
        raise ValueError(f"NaN in latest-month features (not enough history?): {bad.to_dict()}")
    return latest


def predicted_price(price, pred_mom_pct):
    """Next-month price implied by a predicted MoM % change."""
    return np.asarray(price) * (1.0 + np.asarray(pred_mom_pct) / 100.0)
