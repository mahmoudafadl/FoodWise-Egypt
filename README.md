# فود وايز مصر (FoodWise Egypt) — منصة ذكاء أسعار الغذاء والإنذار المبكر

**فود وايز مصر** هي منصة ذكية لمتابعة وتحليل وتوقع أسعار السلع الغذائية في مصر (57 سلعة أساسية)، من خلال دمج البيانات الرسمية مع مؤشرات الاقتصاد والطقس والتحديثات اليومية الحية، لتقديم توقعات الشهر القادم وتنبيهات المخاطر مبكراً.

**FoodWise Egypt** is an end-to-end Data Science and Machine Learning decision-support system designed to monitor, analyze, and forecast food commodity price movements in Egypt. By integrating official historical food prices with macroeconomic shocks, multi-region agricultural climate data, automated daily live feeds, and explainable AI (XAI), the system provides next-month price forecasts, risk classifications, anomaly alerts, and transparent forecast drivers.

---

## Problem Statement
Food price volatility in Egypt is driven by interactions between exchange-rate movements, inflation dynamics, seasonal agricultural cycles, and extreme weather events. Traditional single-variable forecasting struggles to capture these multi-dimensional shocks. **FoodWise Egypt** bridges this gap by combining historical official series with automated live data collection to deliver monthly forecasts and early-warning insights for consumers, traders, and decision-makers.

---

## System Architecture & Pipeline

```text
[Historical & H2 2026 Sources: 2015–2026]        [Automated Daily Live APIs]
 ├── CAPMAS Food Prices (Jan 2015 – Jun 2026)     ├── open.er-api.com (Daily USD/EGP)
 ├── CBE FX, Inflation & Policy Rates (to Nov 26) └── Open-Meteo 4 Regions (Daily Weather)
 └── Open-Meteo Historical Weather (4 Regions)             │ (`scripts/collect_daily_live.py`
          │                                                │   -> `data/live/*.csv`)
          ▼                                                ▼
[Data Engineering & Monthly Update (`scripts/build_dataset.py` & `src/pipeline_update.py`)]
 ├── Unified Monthly Granularity (143 Months: Jan 2015 – Nov 2026; 8,151 rows)
 ├── 57 Continuous Commodities (ID-based stitching & anomaly sanitization)
 ├── Recursive H2 2026 Continuation (Jul–Nov 2026) & Month-End Daily Aggregation
 └── Multi-Region Climate Aggregation (Heatwaves ≥ 35°C, Cold Stress ≤ 7°C, Anomalies)
          │
          ▼
[Feature Engineering & Selection (`src/features.py` + `src/selected_features.json`)]
 ├── 15 Selected Features (zero look-ahead leakage):
 │    ├── Momentum & Volatility: mom_lag1, mom_lag3, mom_lag12, mom_roll_mean3, mom_roll_std6
 │    ├── Seasonality & Identity: seas_cur, seas_next, month_sin, month_cos, item_code
 │    ├── Macroeconomic Pass-Through: usd_mom_pct, headline_inf_lag1
 │    └── Agricultural Climate: nat_agro_temp_mean, nat_heatwave_days_avg, nat_cold_days_avg
          │
          ▼
[ML Modeling, Risk & XAI (`notebooks/04` & `05` -> `models/foodwise_bundle.joblib` + `src/train_risk.py`)]
 ├── Forecasting: Global Pooled LightGBM predicting MoM % Change (Date-based TimeSeriesSplit)
 ├── Risk & Alerts: Forecast-quantile Risk Cutoffs + Rolling Z-Score + Walk-Forward Isolation Forest
 └── Explainability: SHAP TreeExplainer decomposing each forecast into 6 readable driver groups
          │
          ▼
[Interactive Web Application (`app/` — Streamlit + Plotly)]
 └── 7 Modules (EN / AR RTL) + Live USD/Weather Feed + Grounded Gemini AI Assistant (`src/chatbot.py`)
```

---

## Deployment & Automated Pipelines
- **Lightweight Runtime Architecture (`~4.4 MB` artifacts):** Processed datasets (`data/processed/`, ~`1.7 MB`) and serialized models/precomputed outputs (`models/`, ~`2.8 MB`) are stored directly in the repository. Streamlit pages read precomputed forecasts, risk tables, and SHAP drivers from `models/*.csv` and `models/*.json` without loading the `.joblib` model on page renders.
- **In-Memory Caching & API Resilience:** Live USD/EGP (`ttl=1h`) and 14-day Cairo weather forecast (`ttl=3h`) calls in `src/live_api.py` use bounded retries (`requests.Session` + `Retry`), range validation, and safe fallback to the latest CSV records if external APIs are unreachable. Dashboard CSV/JSON loaders in `app/utils.py` use a 10-minute cache (`ttl=600`) to pick up pipeline updates automatically.
- **GitHub Actions Automation (`.github/workflows/`):**
  - `daily_live_collect.yml`: Runs daily (`20:00 UTC` / `22:00 Cairo`) to fetch USD/EGP and 4-region daily weather into `data/live/daily_usd.csv` and `data/live/daily_weather_4regions.csv` (idempotent upsert; preserves full history).
  - `monthly_pipeline.yml`: Runs on the 1st of every month (`02:00 UTC` / `04:00 Cairo`, or via manual dispatch) to aggregate the completed month's daily logs, append to `data/processed/`, run `src/features.py` → `models/foodwise_bundle.joblib` → `src/train_risk.py`, and commit refreshed forecasts.
  - `wake_up.yml`: Runs every 6 hours via headless Chromium (Playwright) to keep the Streamlit Cloud deployment responsive.
- **Live Hosting & Share Preview (`docs/`):**
  - **Streamlit Cloud App:** [foodwise-egypt.streamlit.app](https://foodwise-egypt.streamlit.app/)
  - **Arabic Share Card (GitHub Pages):** [mahmoudafadl.github.io/FoodWise-Egypt](https://mahmoudafadl.github.io/FoodWise-Egypt/) serves an Open Graph preview card (`docs/og-preview.png`) with Arabic metadata and redirects visitors directly to the live app.

---

## Data Sources & Attribution
1. **Food Commodity Prices:** Central Agency for Public Mobilization and Statistics (**CAPMAS**), Egypt — compiled via [Hugging Face Dataset Repository](https://huggingface.co/datasets/electricsheepafrica/africa-egypt-capmas-average-consumer-prices-for-key-food-items-577207dc) (official monthly retail series from **Jan 2015 – Jun 2026**, continued through **Nov 2026** via macro- and weather-aligned recursive model forecasts).
2. **Macroeconomic Indicators:** Central Bank of Egypt (**CBE**) Official Historical Statistics (**Jan 2015 – Nov 2026**) + daily live USD/EGP feed (`open.er-api.com`):
   - Daily USD/EGP Buy & Sell Exchange Rates (aggregated to monthly mean, close, MoM %, and volatility).
   - Monthly Inflation Rates (Headline CPI, Core CPI, Regulated Items, and Fruits & Vegetables).
   - Monetary Policy Committee (MPC) Overnight Deposit & Lending Rates.
3. **Climate & Agricultural Weather Data:** [Open-Meteo Historical Archive & Forecast APIs](https://open-meteo.com/) covering 4 strategic Egyptian regions:
   - **Greater Cairo** (Consumption hub & poultry production belt)
   - **West Delta — Beheira** (Reclaimed agricultural lands & horticulture)
   - **East Delta — Sharqia** (Staple grains & poultry farming)
   - **Upper Egypt — Minya** (Continental climate & early harvest cycles)

---

## Modeling Methodology & Performance
- **Target Formulation (Inflation-Proof Forecasting):** Tree-based models cannot extrapolate beyond historical price ceilings. Instead of predicting raw prices directly, global pooled models are trained across all 57 commodities (`7,068` modeling rows covering `2016-02` – `2026-05` targets after 12-month lags and target shift) to predict **Month-over-Month Percentage Price Change ($\Delta P\%$)**, reconstructed via:
  $$\hat{P}_{t+1} = P_t \times (1 + \widehat{\Delta P}\%)$$
- **Strict Leakage Prevention:** Evaluated using chronological **Walk-Forward Time-Series Cross-Validation** (`TimeSeriesSplit`, 5 folds, 12-month test windows, 1-month gap) plus an untouched **24-month holdout**, split strictly across **unique calendar dates**.
- **Model Selection (`models/metadata.json`):** **LightGBM** selected over XGBoost by CV RMSE:
  - **Cross-Validation (LightGBM):** `RMSE = 8.821`, `MAE = 4.327`, `MAPE = 4.157%`, `Direction Accuracy = 73.0%`
  - **24-Month Holdout (LightGBM):** `RMSE = 8.150`, `MAE = 3.628`, `MAPE = 3.532%`, `Direction Accuracy = 68.8%`
- **Explainable AI (SHAP):** Computed via `shap.TreeExplainer` inside `src/train_risk.py`, grouping the 15 features into 6 readable drivers (*Seasonality*, *Recent price trend*, *Item identity*, *Weather*, *Inflation*, *Exchange rate*).
- **Early Warning & Risk Scoring (`src/train_risk.py`):** Combines forecast-quantile cutoffs (calibrated separately for *Vegetables & Fruits* vs. other commodities), rolling 12-month Z-scores (`|Z| >= 2.0` with a 1-point std floor), and walk-forward Isolation Forest scores (`95th` percentile) to classify commodities into **Low**, **Medium**, or **High** price-surge risk.

---

## Application Modules (7 Pages · Bilingual العربية RTL / English LTR)
The interface defaults to **Arabic (RTL)** (`app/i18n.py`) with instant switching to **English (LTR)** from the sidebar, including localized commodity/category/month labels, full mobile responsiveness (`<= 640px`), auto-collapsing mobile navigation drawer (`st.iframe`), and cross-OS SVG icons.

1. **Market Overview:** KPI summary cards, normalized food price index trend, top price movers, and category-month model risk heatmap.
2. **Price Explorer:** Interactive historical price trajectories (with up to 5-commodity comparison) and CBE macroeconomic highlight cards.
3. **Price Forecast:** Next-month price & % change predictions, 80% error range, 12-month out-of-sample backtest, SHAP driver breakdown, and live USD/weather + daily collector status.
4. **Economic Impact:** Dual-axis co-movement charts, correlation heatmap, and 0–6 month lag-response analysis linking USD exchange rates, inflation, and policy rates to food prices.
5. **Weather Impact:** Regional climate comparison across Cairo, Beheira, Sharqia, and Minya and exploratory scatter relationships with food prices.
6. **Alerts & Risk:** Automated early-warning feed highlighting abnormal price movements, high/medium risk commodities, and historical anomaly markers.
7. **AI Assistant:** Bilingual Arabic/English conversational guide (`src/chatbot.py` powered by Gemini with offline CSV fallback and pre-LLM scope/code guardrails) grounded on all 57 commodities, forecasts, macro/weather snapshots, and platform walkthroughs.

---

## Repository Structure
```text
├── .github/workflows/            # Daily collector, monthly pipeline, and keep-alive workflows
├── .streamlit/                   # Light theme configuration (`config.toml`)
├── app/                          # Streamlit multi-page app (`main.py`, `i18n.py`, `sidebar.py`, `theme.py`, 7 pages)
├── data/
│   ├── raw/                      # Original untouched datasets (through Jun 2026)
│   ├── months 7 to 12 - 2026/    # H2 2026 macro & regional weather sources (Jul–Nov 2026)
│   ├── live/                     # Daily collected USD/EGP and 4-region weather CSV logs
│   └── processed/                # Unified master datasets read by the app and pipeline
├── docs/                         # Capstone docs (planning, schema, UI/UX) & GitHub Pages OG preview card
├── models/                       # Serialized model bundle, metadata, OOF backtest, risk & alert tables
├── notebooks/                    # Step-by-step audit, EDA, feature engineering/selection, modeling, XAI
├── scripts/                      # ETL builders (`build_dataset.py`), daily collector & monthly runner
├── src/                          # Core modules (`features.py`, `live_api.py`, `pipeline_update.py`, `train_risk.py`, `chatbot.py`)
├── tests/                        # Automated pipeline, leakage, aggregation & chatbot unit tests
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quickstart & Common Commands

```bash
# 1. Clone the repository
git clone https://github.com/mahmoudafadl/FoodWise-Egypt.git
cd FoodWise-Egypt

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Configure Gemini API key for AI Assistant (falls back offline if omitted)
# Create .streamlit/secrets.toml (git-ignored) with:
# GEMINI_API_KEY = "your-google-ai-studio-key"

# 5. Run the Streamlit application
streamlit run app/main.py
```

### Optional Pipeline & Testing Commands
```bash
# Run automated unit tests
python -m unittest discover -s tests -v

# Collect today's live USD/EGP & 4-region weather into data/live/
python scripts/collect_daily_live.py

# Reconstruct H2 2026 (Jul–Nov) recursively from Jun 2026 and rebuild Dec 2026 forecast
python scripts/run_monthly_pipeline.py --backfill-h2

# Aggregate a completed month from data/live/ and update forecasts & risk tables
python scripts/run_monthly_pipeline.py --month 2026-12

# Rebuild risk tables & SHAP explanations from existing master dataset + model bundle
python -m src.train_risk
```

---

## Project Team (DEPI AI & Data Science Track)
- **Mahmoud Abbas**
- **Ahmed Abdelhamed**
- **Sara Elbably**
- **Basmala Sobhy**
- **Mostafa Ahmed**

---

## Copyright & License
**Copyright © 2026 FoodWise Egypt Team (DEPI AI & Data Science Track) — All Rights Reserved.**

This project's source code, ML pipelines, and interface are proprietary to the team listed above and shared publicly strictly for capstone evaluation and portfolio review. Commercial use, redistribution, or republication without prior written permission is prohibited. See [LICENSE](LICENSE) for full terms.
