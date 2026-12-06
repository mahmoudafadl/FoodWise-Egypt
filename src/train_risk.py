"""
Risk levels, anomaly alerts and explanations for FoodWise Egypt (member 4).

Run from the project root to rebuild the files after new data arrives:
    python -m src.train_risk

Creates in models/:
    risk_summary.csv  one row per item: next-month forecast, direction, risk level, range, alerts, explanation
    alerts.csv        every item and month (backtest from out-of-sample predictions + the live forecast)
    risk_config.json  settings, cutoffs and validation numbers

Used by the app:
    classify_risk(pred, group, config)   risk level for one forecast
    explain_forecast(...)                SHAP contributions grouped into readable drivers
"""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest

try:
    from src import features as F
except ImportError:                      # when src/ itself is on sys.path
    import features as F

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ settings
VOLATILE_CATEGORY = "Vegetables & Fruits"
SURGE_THRESHOLD = {"Veg": 10.0, "Other": 5.0}      # a rise of this size or more next month = surge
STD_FLOOR = 1.0                                    # minimum std used in the Z-score (points)
Z_ALERT = 2.0                                      # |Z| >= 2 = unusual change this month
MEDIUM_Q, HIGH_Q = 0.70, 0.90                      # risk cutoffs = quantiles of out-of-sample predictions
STABLE_THRESHOLD = 1.0                             # |predicted change| below this = Stable
ERROR_QUANTILES = (0.10, 0.90)                     # 80% error range
IF_FEATURES = ["z", "change", "std6"]
IF_ALERT_QUANTILE = 0.95
TEST_SPLITS = ["cv_fold_5", "holdout"]
CALIBRATION_SPLITS = ["cv_fold_1", "cv_fold_2", "cv_fold_3", "cv_fold_4"]

GROUP_LABELS = {"seasonality": "Seasonality", "recent price trend": "Recent price trend",
                "item identity": "Item identity", "weather": "Weather",
                "inflation": "Inflation", "exchange rate": "Exchange rate"}


# ------------------------------------------------------------------ small helpers
def get_group(category):
    """Vegetables & Fruits are much more volatile than everything else."""
    return np.where(pd.Series(category).to_numpy() == VOLATILE_CATEGORY, "Veg", "Other")


def get_direction(pred):
    pred = np.asarray(pred, dtype=float)
    return np.select([pred >= STABLE_THRESHOLD, pred <= -STABLE_THRESHOLD], ["Up", "Down"], default="Stable")


def classify_risk(pred, group, config):
    """Risk level (Low / Medium / High) of forecasts. pred and group can be single values or arrays."""
    pred = np.atleast_1d(np.asarray(pred, dtype=float))
    group = np.atleast_1d(np.asarray(group))
    cut = config["risk_cutoffs"]
    medium = np.array([cut[g]["medium"] for g in group])
    high = np.array([cut[g]["high"] for g in group])
    return np.select([pred >= high, pred >= medium], ["High", "Medium"], default="Low")


# ------------------------------------------------------------------ anomaly signals
def compute_signals(master):
    """Monthly change of every item, rolling Z-score (previous 12 months only) and 6-month volatility."""
    m = master[["filter_id", "date", "price"]].sort_values(["filter_id", "date"]).copy()
    m["change"] = m.groupby("filter_id")["price"].pct_change(fill_method=None) * 100
    g = m.groupby("filter_id")["change"]
    m["mean12"] = g.transform(lambda s: s.shift(1).rolling(12, min_periods=6).mean())
    m["std12"] = g.transform(lambda s: s.shift(1).rolling(12, min_periods=6).std())
    m["std6"] = g.transform(lambda s: s.rolling(6).std())
    m["z"] = (m["change"] - m["mean12"]) / m["std12"].clip(lower=STD_FLOOR)
    return m


def add_oof_signals(oof, signals, pred_col):
    """Attach group, surge label, Z-score and a walk-forward Isolation Forest score to the out-of-sample predictions."""
    d = oof.copy()
    d["group"] = get_group(d["category_en"])
    d["surge"] = (d["actual_next_change"] >= d["group"].map(SURGE_THRESHOLD)).astype(int)
    d = d.merge(signals[["filter_id", "date", "change", "z", "std6"]], on=["filter_id", "date"], how="left")

    history = signals.dropna(subset=IF_FEATURES)
    d["if_score"] = np.nan
    for split, part in d.groupby("split"):
        start = part["date"].min()
        train = history[history["date"] < start - pd.DateOffset(months=1)]
        iso = IsolationForest(n_estimators=200, random_state=42).fit(train[IF_FEATURES])
        d.loc[part.index, "if_score"] = -iso.score_samples(part[IF_FEATURES])
    d["error"] = d["actual_next_change"] - d[pred_col]
    return d


# ------------------------------------------------------------------ cutoffs, ranges, validation
def _level_table(df, level_col):
    t = df.groupby(level_col).agg(rows=("surge", "size"), surges=("surge", "sum"), surge_rate=("surge", "mean"))
    return t.reindex(["High", "Medium", "Low"]).fillna(0)


def fit_config(d, pred_col, best_model, last_data_month):
    """Final cutoffs and ranges (from all out-of-sample predictions) + validation numbers."""
    cutoffs, error_range = {}, {}
    for g in ["Veg", "Other"]:
        sub = d[d["group"] == g]
        cutoffs[g] = {"medium": float(sub[pred_col].quantile(MEDIUM_Q)), "high": float(sub[pred_col].quantile(HIGH_Q))}
        low, high = sub["error"].quantile(list(ERROR_QUANTILES))
        error_range[g] = {"low": float(low), "high": float(high)}

    # Honest test of the risk levels: cutoffs from folds 1-4, levels checked on fold 5 + holdout
    train_d = d[d["split"].isin(CALIBRATION_SPLITS)]
    test_d = d[d["split"].isin(TEST_SPLITS)].copy()
    cal = {g: {"medium": float(train_d.loc[train_d["group"] == g, pred_col].quantile(MEDIUM_Q)),
               "high": float(train_d.loc[train_d["group"] == g, pred_col].quantile(HIGH_Q))} for g in ["Veg", "Other"]}
    test_d["level"] = classify_risk(test_d[pred_col].to_numpy(), test_d["group"].to_numpy(), {"risk_cutoffs": cal})
    table = _level_table(test_d, "level")
    validation = {lvl: {"rows": int(r["rows"]), "surges": int(r["surges"]), "surge_rate": round(float(r["surge_rate"]), 4)}
                  for lvl, r in table.iterrows()}

    # Model accuracy on out-of-sample predictions (for a backtest view)
    def accuracy(df):
        err = df["actual_next_change"] - df[pred_col]
        moved = df["actual_next_change"].abs() >= 0.5
        return {"rows": int(len(df)), "RMSE": round(float(np.sqrt((err ** 2).mean())), 3),
                "MAE": round(float(err.abs().mean()), 3),
                "direction_accuracy": round(float((np.sign(df.loc[moved, "actual_next_change"]) == np.sign(df.loc[moved, pred_col])).mean()), 3)}
    model_accuracy = {"all_periods": {"All": accuracy(d), "Veg": accuracy(d[d["group"] == "Veg"]), "Other": accuracy(d[d["group"] == "Other"])},
                      "holdout": {"All": accuracy(d[d["split"] == "holdout"])}}

    return {
        "model": best_model, "last_data_month": str(pd.Timestamp(last_data_month).date()),
        "oof_range": [str(d["date"].min().date()), str(d["date"].max().date())],
        "surge_threshold_pct": SURGE_THRESHOLD, "volatile_category": VOLATILE_CATEGORY,
        "z_score": {"std_floor": STD_FLOOR, "alert_abs_z": Z_ALERT, "months_window": 12},
        "isolation_forest": {"features": IF_FEATURES, "alert_quantile": IF_ALERT_QUANTILE,
                             "history_alert_threshold": float(d["if_score"].quantile(IF_ALERT_QUANTILE))},
        "risk_quantiles": {"medium": MEDIUM_Q, "high": HIGH_Q},
        "risk_cutoffs": cutoffs, "risk_validation_test_periods": validation,
        "stable_threshold_pct": STABLE_THRESHOLD,
        "error_range_pts": error_range, "error_range_quantiles": list(ERROR_QUANTILES),
        "model_accuracy": model_accuracy,
    }


# ------------------------------------------------------------------ explanations
def explain_forecast(pipeline, explainer, X_rows, feature_groups):
    """
    SHAP contributions (in % points of price change) summed into feature groups.
    X_rows: DataFrame with the model features (one or many rows, e.g. after a What-If change).
    Returns (table with one column per group, base value). base + sum of a row = the forecast.
    """
    X_t = pipeline.named_steps["prep"].transform(X_rows)
    values = explainer.shap_values(X_t)
    contrib = pd.DataFrame(values, columns=X_t.columns, index=X_rows.index)
    grouped = pd.DataFrame({g: contrib[cols].sum(axis=1) for g, cols in feature_groups.items()})
    return grouped, float(np.ravel(explainer.expected_value)[0])


def top_drivers(row, n=3):
    """Largest contributions of one row as [{Driver, Value}] (the format the forecast page expects)."""
    top = row.reindex(row.abs().sort_values(ascending=False).index)[:n]
    return [{"Driver": GROUP_LABELS[g], "Value": round(float(v), 2)} for g, v in top.items()]


def make_sentence(pred, drivers):
    parts = ["{} ({:+.1f} pts)".format(x["Driver"].lower(), x["Value"]) for x in drivers]
    return "Forecast {:+.1f}%. Main drivers: {}.".format(pred, ", ".join(parts))


# ------------------------------------------------------------------ tables
def _score_inference_month(rows: pd.DataFrame, pred: np.ndarray, signals: pd.DataFrame,
                           history: pd.DataFrame, config: dict, dt: pd.Timestamp) -> pd.DataFrame:
    """Compute next-month forecast, risk level, 80% error range, Z-score and Isolation Forest flags for one month."""
    now = signals[signals["date"] == dt].set_index("filter_id")
    train = history[history["date"] < dt]
    iso = IsolationForest(n_estimators=200, random_state=42).fit(train[IF_FEATURES])
    if_threshold = float(np.quantile(-iso.score_samples(train[IF_FEATURES]), IF_ALERT_QUANTILE))

    t = rows[["filter_id", "filter_en", "category_en", "date", "price"]].rename(columns={"date": "last_data_month"}).copy()
    t["forecast_month"] = t["last_data_month"] + pd.DateOffset(months=1)
    t["group"] = get_group(t["category_en"])
    t["pred_mom_pct"] = pred
    t["pred_price"] = F.predicted_price(t["price"], pred)
    t["direction"] = get_direction(pred)
    t["risk_level"] = classify_risk(pred, t["group"].to_numpy(), config)
    t["range_low_pct"] = pred + t["group"].map({g: r["low"] for g, r in config["error_range_pts"].items()})
    t["range_high_pct"] = pred + t["group"].map({g: r["high"] for g, r in config["error_range_pts"].items()})
    t["range_low_price"] = F.predicted_price(t["price"], t["range_low_pct"])
    t["range_high_price"] = F.predicted_price(t["price"], t["range_high_pct"])
    t["change_this_month"] = t["filter_id"].map(now["change"])
    t["z_score"] = t["filter_id"].map(now["z"])
    t["unusual_change"] = t["z_score"].abs() >= Z_ALERT
    t["if_score"] = -iso.score_samples(now.loc[t["filter_id"], IF_FEATURES])
    t["strange_month"] = t["if_score"] >= if_threshold
    return t


def build_risk_table(master, bundle, signals, config, feature_groups, inference=None):
    """One row per item: forecast for the month after the last data month."""
    if inference is None:
        inference = F.build_features(master, is_inference=True, categories=bundle["categories"])
    latest = F.latest_inference_rows(inference, selected=bundle["features"]).reset_index(drop=True)
    pipeline = bundle["pipelines"][bundle["best_model"]]
    X_now = latest[bundle["features"]]
    pred = pipeline.predict(X_now)

    explainer = shap.TreeExplainer(pipeline.named_steps["model"])
    grouped, _ = explain_forecast(pipeline, explainer, X_now, feature_groups)

    last_date = master["date"].max()
    history = signals.dropna(subset=IF_FEATURES)
    t = _score_inference_month(latest, pred, signals, history, config, last_date)

    drivers = [top_drivers(grouped.iloc[i]) for i in range(len(t))]
    t["explanation"] = [make_sentence(p, dr) for p, dr in zip(pred, drivers)]
    return t, drivers


def build_post_oof_alerts(master, bundle, signals, config, oof_max_date, inference=None):
    """Score every completed month strictly between oof_max_date and the latest month so alerts.csv stays continuous."""
    if inference is None:
        inference = F.build_features(master, is_inference=True, categories=bundle["categories"])
    last_date = master["date"].max()
    pipeline = bundle["pipelines"][bundle["best_model"]]
    history = signals.dropna(subset=IF_FEATURES)
    post_dates = sorted(d for d in master["date"].unique() if oof_max_date < pd.Timestamp(d) < last_date)
    frames = []
    for dt in post_dates:
        dt_ts = pd.Timestamp(dt)
        rows = inference[inference["date"] == dt_ts].sort_values("filter_id").reset_index(drop=True)
        if rows.empty or rows[bundle["features"]].isna().any().any():
            continue
        pred = pipeline.predict(rows[bundle["features"]])
        scored = _score_inference_month(rows, pred, signals, history, config, dt_ts)
        scored = scored.rename(columns={"last_data_month": "date"})
        scored["source"], scored["split"] = "live", "live_history"
        scored["actual_next_change"], scored["surge_happened"] = np.nan, np.nan
        frames.append(scored)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def flatten_drivers(table, drivers):
    """top_drivers as driver_1, driver_1_value, ... columns (CSV friendly)."""
    out = table.copy()
    for k in range(3):
        out["driver_{}".format(k + 1)] = [dr[k]["Driver"] for dr in drivers]
        out["driver_{}_value".format(k + 1)] = [dr[k]["Value"] for dr in drivers]
    return out


ALERT_COLUMNS = ["source", "split", "filter_id", "filter_en", "category_en", "group", "date", "forecast_month", "price",
                 "change_this_month", "pred_mom_pct", "direction", "risk_level", "range_low_pct", "range_high_pct",
                 "z_score", "unusual_change", "if_score", "strange_month", "actual_next_change", "surge_happened", "is_alert"]


def build_alerts(d, risk_table, config, pred_col, post_oof_history=None):
    """History (out-of-sample backtest + completed post-OOF months) + the live forecast."""
    h = d.rename(columns={pred_col: "pred_mom_pct", "last_change": "change_this_month", "z": "z_score"}).copy()
    h["source"] = "backtest"
    h["forecast_month"] = h["date"] + pd.DateOffset(months=1)
    h["direction"] = get_direction(h["pred_mom_pct"])
    h["risk_level"] = classify_risk(h["pred_mom_pct"].to_numpy(), h["group"].to_numpy(), config)
    h["range_low_pct"] = h["pred_mom_pct"] + h["group"].map({g: r["low"] for g, r in config["error_range_pts"].items()})
    h["range_high_pct"] = h["pred_mom_pct"] + h["group"].map({g: r["high"] for g, r in config["error_range_pts"].items()})
    h["unusual_change"] = h["z_score"].abs() >= Z_ALERT
    h["strange_month"] = h["if_score"] >= config["isolation_forest"]["history_alert_threshold"]
    h["surge_happened"] = h["surge"].astype(float)

    live = risk_table.rename(columns={"last_data_month": "date"}).copy()
    live["source"], live["split"] = "live", "live"
    live["actual_next_change"], live["surge_happened"] = np.nan, np.nan

    keep_cols = [c for c in ALERT_COLUMNS if c != "is_alert"]
    parts = [h[[c for c in keep_cols if c in h.columns]]]
    if post_oof_history is not None and not post_oof_history.empty:
        parts.append(post_oof_history[[c for c in keep_cols if c in post_oof_history.columns]])
    parts.append(live[[c for c in keep_cols if c in live.columns]])

    alerts = pd.concat(parts, ignore_index=True)
    alerts["is_alert"] = (alerts["risk_level"] != "Low") | alerts["unusual_change"]
    return alerts[ALERT_COLUMNS].drop_duplicates(subset=["date", "filter_id"], keep="last").sort_values(["date", "filter_id"]).reset_index(drop=True)


# ------------------------------------------------------------------ checks and main
def check_outputs(risk_table, drivers, alerts, config):
    """Simple tests. Raises AssertionError if something is wrong."""
    assert len(risk_table) == 57 and risk_table["filter_id"].is_unique
    key = ["pred_mom_pct", "pred_price", "direction", "risk_level", "range_low_pct", "range_high_pct",
           "z_score", "if_score", "explanation"]
    assert risk_table[key].notna().all().all(), "NaN in the risk table"
    assert set(risk_table["risk_level"]) <= {"Low", "Medium", "High"}
    assert (risk_table.loc[risk_table["risk_level"] == "High", "pred_mom_pct"] > 0).all()
    assert all(len(dr) == 3 for dr in drivers)
    assert alerts[["pred_mom_pct", "risk_level", "direction"]].notna().all().all()
    assert (alerts.loc[alerts["source"] == "backtest", "actual_next_change"].notna()).all()
    assert set(alerts["source"]) == {"backtest", "live"}
    assert alerts.duplicated(["date", "filter_id"]).sum() == 0
    assert config["risk_cutoffs"]["Veg"]["high"] > config["risk_cutoffs"]["Veg"]["medium"]


def run_all(root=None, save=True):
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    models = root / "models"
    master = pd.read_csv(root / "data/processed/master_food_dataset.csv", encoding="utf-8-sig")
    master["date"] = pd.to_datetime(master["date"])
    master = master.sort_values(["filter_id", "date"]).reset_index(drop=True)
    oof = pd.read_csv(models / "oof_predictions.csv", parse_dates=["date"])
    bundle = joblib.load(models / "foodwise_bundle.joblib")
    feature_groups = json.load(open(models / "metadata.json"))["feature_groups"]
    pred_col = "pred_" + bundle["best_model"]

    signals = compute_signals(master)
    d = add_oof_signals(oof, signals, pred_col)
    config = fit_config(d, pred_col, bundle["best_model"], master["date"].max())
    inference = F.build_features(master, is_inference=True, categories=bundle["categories"])
    risk_table, drivers = build_risk_table(master, bundle, signals, config, feature_groups, inference=inference)
    post_oof = build_post_oof_alerts(master, bundle, signals, config, oof["date"].max(), inference=inference)
    alerts = build_alerts(d, risk_table, config, pred_col, post_oof_history=post_oof)
    check_outputs(risk_table, drivers, alerts, config)

    summary = flatten_drivers(risk_table, drivers)
    if save:
        summary.to_csv(models / "risk_summary.csv", index=False)
        alerts.to_csv(models / "alerts.csv", index=False)
        config["created_with"] = "src/train_risk.py"
        (models / "risk_config.json").write_text(json.dumps(config, indent=2))
    return {"risk_summary": summary, "alerts": alerts, "config": config}


def main():
    out = run_all(save=True)
    s = out["risk_summary"]
    print("Saved models/risk_summary.csv ({} items), models/alerts.csv ({} rows), models/risk_config.json".format(len(s), len(out["alerts"])))
    print("Forecast month:", s["forecast_month"].iloc[0].date(), "| risk levels:",
          s["risk_level"].value_counts().reindex(["High", "Medium", "Low"]).fillna(0).astype(int).to_dict())


if __name__ == "__main__":
    main()
