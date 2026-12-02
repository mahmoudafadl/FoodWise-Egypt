"""
Model access for the Streamlit app (used by the What-If simulator in the Price Forecast page).

Everything the pages show by default (forecast, risk level, drivers, alerts) is precomputed by
src/train_risk.py and read from models/*.csv. This module is only for things that must be
calculated live: a forecast after the user changes some inputs.

Functions
    load_model_artifacts()      load the saved model bundle (None if it cannot be opened)
    build_explainer(bundle)     SHAP explainer (build once, reuse)
    latest_feature_rows(...)    model features of every item for the latest month
    apply_scenario(...)         copy of a feature row with some inputs changed
    predict_next_month(...)     forecast, direction, risk level and top drivers for one feature row
"""
import json
from pathlib import Path

import joblib
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
BUNDLE_FILE = "best_forecast_model.joblib"

# The only model inputs a scenario may change (everything else comes from the item's own price history)
SCENARIO_FEATURES = ["usd_mom_pct", "nat_agro_temp_mean", "nat_heatwave_days_avg", "nat_cold_days_avg"]


def _risk_module():
    """train_risk is imported only when needed (it loads shap)."""
    try:
        from src import train_risk
    except ImportError:
        import train_risk
    return train_risk


def _features_module():
    try:
        from src import features
    except ImportError:
        import features
    return features


def load_model_artifacts():
    """Load the saved bundle (pipelines, feature list, categories). Returns None if it cannot be opened."""
    path = MODELS_DIR / BUNDLE_FILE
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:          # for example a scikit-learn version mismatch
        return None


def load_feature_groups():
    """Feature groups used to turn SHAP values into readable drivers."""
    path = MODELS_DIR / "metadata.json"
    return json.loads(path.read_text())["feature_groups"] if path.exists() else {}


def group_labels():
    """Readable names of the feature groups (keys of the contributions Series)."""
    return _risk_module().GROUP_LABELS


def build_explainer(bundle):
    import shap
    pipeline = bundle["pipelines"][bundle["best_model"]]
    return shap.TreeExplainer(pipeline.named_steps["model"])


def latest_feature_rows(history, bundle):
    """
    Model features of every item for the most recent month in `history` (the full master table).
    Returns the identifier columns plus the model features, one row per item.
    """
    F = _features_module()
    inference = F.build_features(history, is_inference=True, categories=bundle["categories"])
    return F.latest_inference_rows(inference).reset_index(drop=True)


def apply_scenario(row_features, **changes):
    """Copy of a feature row with some inputs replaced, e.g. apply_scenario(row, usd_mom_pct=5.0)."""
    unknown = [k for k in changes if k not in SCENARIO_FEATURES]
    if unknown:
        raise ValueError("These inputs cannot be changed in a scenario: {}".format(unknown))
    out = row_features.copy()
    for name, value in changes.items():
        if value is not None:
            out[name] = float(value)
    return out


def predict_next_month(row_features, current_price, bundle=None, config=None, explainer=None, group="Other"):
    """
    Forecast for ONE item from its feature row (one-row DataFrame).
    Returns a dict:
        predicted_pct_change, predicted_price, direction, risk_level,
        top_drivers  (list of {Driver, Value}, % points), explanation (sentence), contributions (Series by group)
    """
    bundle = bundle or load_model_artifacts()
    if bundle is None:
        raise RuntimeError("The forecasting model could not be loaded")
    R = _risk_module()
    config = config or {}
    stable = config.get("stable_threshold_pct", R.STABLE_THRESHOLD)

    pipeline = bundle["pipelines"][bundle["best_model"]]
    X = row_features[bundle["features"]]
    pct = float(pipeline.predict(X)[0])

    result = {
        "predicted_pct_change": pct,
        "predicted_price": float(current_price) * (1 + pct / 100.0),
        "direction": "Up" if pct >= stable else ("Down" if pct <= -stable else "Stable"),
        "risk_level": str(R.classify_risk(pct, group, config)[0]) if config.get("risk_cutoffs") else None,
        "top_drivers": [], "explanation": "", "contributions": None,
    }
    if explainer is not None:
        grouped, _ = R.explain_forecast(pipeline, explainer, X, load_feature_groups())
        drivers = R.top_drivers(grouped.iloc[0])
        result["top_drivers"] = drivers
        result["explanation"] = R.make_sentence(pct, drivers)
        result["contributions"] = grouped.iloc[0]
    return result
