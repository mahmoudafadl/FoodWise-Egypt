# `models/` : what each file is

Everything the app shows is read from these files. The app does not load the `.joblib` model on page renders: the forecasts, risk tables, and SHAP drivers are calculated offline (or via `scripts/run_monthly_pipeline.py` / `src/train_risk.py`) and saved here.

All changes are in **percent** (3.5 means +3.5%) and all prices in **EGP**.

| File | Created by | What it holds | Read by |
|---|---|---|---|
| `foodwise_bundle.joblib` | `notebooks/04_forecasting_models.ipynb` | The trained models (LightGBM and XGBoost) | `src/train_risk.py`, `src/pipeline_update.py` |
| `metadata.json` | `notebooks/04_forecasting_models.ipynb` | Model settings, accuracy numbers, feature groups | `src/train_risk.py` |
| `oof_predictions.csv` | `notebooks/04_forecasting_models.ipynb` | Honest (out-of-sample) forecasts for 2019-06 to 2026-05, next to what really happened | `src/train_risk.py`, `notebooks/05_anomaly_and_shap_xai.ipynb` |
| `item_stats.csv` | `notebooks/04_forecasting_models.ipynb` | How volatile each item is | `notebooks/05_anomaly_and_shap_xai.ipynb` |
| `latest_forecast.csv` | `notebooks/04_forecasting_models.ipynb` / `src/pipeline_update.py` | The forecast for the next month, one row per item | Consistency checks & monitoring |
| `risk_summary.csv` | `python -m src.train_risk` | Forecast, range, direction, risk level and explanation per item | Price Forecast page, Alerts & Risk page |
| `alerts.csv` | `python -m src.train_risk` | Risk and alert history of every item and month, plus the current forecast | Alerts & Risk page, Market Overview page, Price Forecast backtest |
| `risk_config.json` | `python -m src.train_risk` | Risk cutoffs, ranges, validation and accuracy numbers | Price Forecast page, Alerts & Risk page |

## How the dates work

- A row dated **t** is a forecast made in month t about month **t + 1**. `last_change` / `change_this_month` is what happened in t, `actual_next_change` is what happened in t + 1.
- In `oof_predictions.csv` and `alerts.csv` (`source = backtest`) every past forecast was made by a model that had **not seen** that month, so they can be used to test rules without leakage.
- Official CAPMAS prices cover **2015-01 to 2026-06**, and months **2026-07 to 2026-11** are continued recursively in `data/processed/master_food_dataset.csv` using observed H2 macro/weather data (`src/pipeline_update.py`), so the current live forecast in `risk_summary.csv` is for **December 2026**.

## `oof_predictions.csv` (4788 rows)

| Column | Meaning |
|---|---|
| `filter_id` | Item id (CAPMAS) |
| `filter_en` | Item name |
| `category_en` | Food category |
| `date` | Month the forecast was made (t) |
| `price` | Price at t (EGP) |
| `split` | Validation period: `cv_fold_1` to `cv_fold_5`, or `holdout` (the last 24 months) |
| `last_change` | Price change observed in month t, in % (t-1 to t) |
| `actual_next_change` | What really happened one month later, in % (t to t+1) |
| `pred_LightGBM` | LightGBM forecast of `actual_next_change`, in % |
| `pred_XGBoost` | XGBoost forecast of `actual_next_change`, in % |

## `item_stats.csv` (57 rows)

| Column | Meaning |
|---|---|
| `filter_id` | Item id |
| `filter_en` | Item name |
| `category_en` | Food category |
| `mean_abs_change` | Average absolute monthly price change, in % |
| `std_change` | Standard deviation of the monthly price change, in % |
| `no_change_share` | Share of months with exactly 0 change (0 to 1) |

## `latest_forecast.csv` (57 rows)

| Column | Meaning |
|---|---|
| `filter_en` | Item name |
| `category_en` | Food category |
| `last_data_month` | Last month in `master_food_dataset.csv` |
| `price` | Price in the last data month (EGP) |
| `pred_mom_pct` | Forecast change for the next month, in % |
| `pred_price` | Forecast price for the next month (EGP) = price x (1 + pred_mom_pct / 100) |

## `risk_summary.csv` (57 rows)

| Column | Meaning |
|---|---|
| `filter_id` | Item id |
| `filter_en` | Item name |
| `category_en` | Food category |
| `last_data_month` | Last month in `master_food_dataset.csv` |
| `price` | Price in that month (EGP) |
| `forecast_month` | The month the forecast is about (`last_data_month + 1`) |
| `group` | `Veg` (Vegetables & Fruits) or `Other` |
| `pred_mom_pct` | Forecast change for `forecast_month`, in % |
| `pred_price` | Forecast price (EGP) |
| `direction` | `Up`, `Down`, or `Stable` (forecast smaller than 1 point either way) |
| `risk_level` | Price surge risk: `Low`, `Medium` or `High` |
| `range_low_pct` | Lower end of the likely range (80%), in % |
| `range_high_pct` | Upper end of the likely range (80%), in % |
| `range_low_price` | Lower end of the range in EGP |
| `range_high_price` | Upper end of the range in EGP |
| `change_this_month` | Price change observed in `last_data_month`, in % |
| `z_score` | How unusual that change is compared with the item's previous 12 months |
| `unusual_change` | True if `|z_score| >= 2` |
| `if_score` | Isolation Forest score (higher = stranger recent pattern) |
| `strange_month` | True if `if_score` is above the 95th percentile |
| `explanation` | One-sentence explanation of the forecast |
| `driver_1` | Largest driver group of the forecast |
| `driver_1_value` | Its contribution, in % points |
| `driver_2` | Second driver group |
| `driver_2_value` | Its contribution, in % points |
| `driver_3` | Third driver group |
| `driver_3_value` | Its contribution, in % points |

## `alerts.csv` (5130 rows)

| Column | Meaning |
|---|---|
| `source` | `backtest` (official out-of-sample history) or `live` (completed post-OOF months + current live forecast) |
| `split` | Same as in `oof_predictions.csv` (`live_history` for completed post-OOF months, `live` for the latest month) |
| `filter_id` | Item id |
| `filter_en` | Item name |
| `category_en` | Food category |
| `group` | `Veg` or `Other` |
| `date` | Month the forecast was made (t) |
| `forecast_month` | The month the forecast is about (t + 1) |
| `price` | Price at t (EGP) |
| `change_this_month` | Price change observed in month t, in % |
| `pred_mom_pct` | Forecast change for t + 1, in % |
| `direction` | `Up`, `Down` or `Stable` |
| `risk_level` | `Low`, `Medium` or `High` |
| `range_low_pct` | Lower end of the likely range, in % |
| `range_high_pct` | Upper end of the likely range, in % |
| `z_score` | Z-score of `change_this_month` |
| `unusual_change` | True if `|z_score| >= 2` |
| `if_score` | Isolation Forest score |
| `strange_month` | True if the score is in the top 5% |
| `actual_next_change` | What really happened in t + 1, in % (empty for `live` rows) |
| `surge_happened` | 1 if a surge followed (rise of 10% or more for Veg, 5% or more for Other), else 0 (empty for `live` rows) |
| `is_alert` | True if `risk_level` is Medium or High, or `unusual_change` is True |

## `metadata.json`

| Key | Meaning |
|---|---|
| `best_model` | Name of the better model (chosen by cross-validation RMSE) |
| `features` | The 15 features the models use, in order |
| `trained_rows` | Number of rows the final models were trained on (`7068`) |
| `last_data_month` | Last month of official training data (`2026-06-01`) |
| `cv_metrics` | Cross-validation results of each model (RMSE, MAE, MAPE, direction accuracy, up/down recall) |
| `holdout_metrics` | Results on the last 24 months |
| `feature_groups` | The 15 features grouped into 6 readable groups (used to explain forecasts) |

## `risk_config.json`

| Key | Meaning |
|---|---|
| `model` | Model the forecasts come from |
| `last_data_month` | Last month in `master_food_dataset.csv` |
| `oof_range` | First and last month of the out-of-sample forecasts |
| `surge_threshold_pct` | A surge is a rise of this size or more one month later: Veg 10%, Other 5% |
| `volatile_category` | Category treated as `Veg` |
| `z_score` | Z-score settings: minimum standard deviation, alert level, months used |
| `isolation_forest` | Isolation Forest settings and alert threshold |
| `risk_quantiles` | Risk levels: top 10% of forecasts = High, next 20% = Medium |
| `risk_cutoffs` | The forecast sizes (%) that start Medium and High, for Veg and Other |
| `risk_validation_test_periods` | Test on periods not used to set the cutoffs: how often a surge followed each risk level |
| `stable_threshold_pct` | Forecasts smaller than this are called Stable |
| `error_range_pts` | Likely-range width around a forecast (10th and 90th percentile of past errors, in points) |
| `error_range_quantiles` | The quantiles used for the range |
| `model_accuracy` | RMSE, MAE and direction accuracy of the out-of-sample forecasts |
| `created_with` | What created the file |

## `foodwise_bundle.joblib`

A Python dictionary:

| Key | Meaning |
|---|---|
| `pipelines` | `{"LightGBM": ..., "XGBoost": ...}`: each a scikit-learn Pipeline with two steps, `prep` (preprocessing) and `model` |
| `best_model` | Name of the better model |
| `features` | The 15 feature names, in the order the pipelines expect |
| `categories` | Levels of `item_code` and `category_code`, needed so the item codes match at prediction time |
| `last_data_month` | Last month of official training data (`2026-06-01`) |

```python
import joblib
bundle = joblib.load("models/foodwise_bundle.joblib")
pipeline = bundle["pipelines"][bundle["best_model"]]
# features come from src/features.py: build_features(history, is_inference=True, categories=bundle["categories"])
```

**Built with `scikit-learn==1.7.2` and `xgboost==3.2.0`** (matching `requirements.txt`).

## Rebuilding the files

### Routine Monthly Update (from `data/live/` daily logs)
Run (or let `.github/workflows/monthly_pipeline.yml` run automatically on the 1st of each month):
```bash
python scripts/run_monthly_pipeline.py --month YYYY-MM
```
This aggregates daily live USD & weather logs, updates `data/processed/master_food_dataset.csv` and `weather_regions_monthly.csv`, updates `models/latest_forecast.csv`, and calls `src/train_risk.py` to rewrite `risk_summary.csv`, `alerts.csv`, and `risk_config.json`.

### Full Model Retraining (when new official CAPMAS data arrives)
1. Update `data/processed/master_food_dataset.csv` (`scripts/build_dataset.py`).
2. Run `notebooks/04_forecasting_models.ipynb` to rewrite `foodwise_bundle.joblib`, `metadata.json`, `oof_predictions.csv`, `item_stats.csv`, and `latest_forecast.csv`.
3. Run `python -m src.train_risk` from the project root to rewrite `risk_summary.csv`, `alerts.csv`, and `risk_config.json`.
4. Commit `data/` and `models/`.

`risk_config.json` and the risk files depend on `oof_predictions.csv` and `metadata.json`, so step 3 always comes after step 2.

## Limits to keep in mind

- Surges are rare outside Vegetables & Fruits, and most of them happened in 2023-2024.
- Risk cutoffs were calculated on the whole out-of-sample history, so the risk counts in `alerts.csv` are descriptive. The fair test of the risk levels is `risk_validation_test_periods` in `risk_config.json`.
- Explanations (`driver_*`, `explanation`) say why the model gave a number, not why prices will really move.
