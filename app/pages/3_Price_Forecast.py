"""Price Forecast page for the FoodWise Egypt Streamlit dashboard."""
from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = APP_DIR.parent
for p in (str(APP_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from sidebar import render_sidebar
from src.features import build_features, get_selected_features
from src.predictor import load_model_artifacts, predict_next_month
from theme import (
    INK,
    INK_2,
    LIME,
    ORANGE,
    apply_theme,
    card,
    card_header,
    footer,
    hero,
    kpi,
    page_header,
    style_chart,
)
from utils import load_master_data

st.set_page_config(
    page_title="Price Forecast | FoodWise Egypt",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()
render_sidebar()

MODEL_FEATURES = get_selected_features()

DISPLAY_RAW_COLUMNS = [
    "usd_sell_end",
    "headline_inflation_mom",
    "core_inflation_mom",
    "cbe_deposit_rate",
    "cbe_lending_rate",
    "nat_temp_anomaly",
    "cairo_temp_mean",
]

CORR_FEATURE_LABELS = [
    ("usd_mom_pct", "USD exchange rate (MoM %)"),
    ("headline_inflation_mom", "Headline inflation (MoM %)"),
    ("lag1_mom", "Recent commodity price (1m lag)"),
    ("core_inflation_mom", "Core inflation (MoM %)"),
    ("cbe_deposit_rate", "CBE deposit rate (%)"),
    ("nat_temp_anomaly", "Temperature anomaly (°C)"),
    ("cbe_lending_rate", "CBE lending rate (%)"),
    ("cairo_temp_mean", "Cairo temperature (°C)"),
]


def next_calendar_month(dt: pd.Timestamp) -> pd.Timestamp:
    """Return the first day of the next calendar month, handling Dec -> Jan transitions."""
    if dt.month == 12:
        return pd.Timestamp(year=dt.year + 1, month=1, day=1)
    return pd.Timestamp(year=dt.year, month=dt.month + 1, day=1)


@st.cache_data(show_spinner=False)
def prepare_forecast_dataset(
    raw_df: pd.DataFrame,
    categories: dict[str, list] | None = None,
) -> pd.DataFrame:
    """
    Build the 15 model features via `build_features` and merge display-only raw columns.

    Display columns are merged on (filter_id, date) with 1:1 validation so row counts
    remain unchanged and the 15 model input features remain untouched.
    """
    featured = build_features(raw_df, is_inference=True, categories=categories)
    featured = featured.sort_values(["filter_id", "date"]).copy()
    featured["mom_pct"] = featured.groupby("filter_id")["price"].pct_change() * 100.0
    featured["lag1_mom"] = featured.groupby("filter_id")["mom_pct"].shift(1)

    raw_work = raw_df.copy()
    raw_work["date"] = pd.to_datetime(raw_work["date"])
    extra_cols = [c for c in DISPLAY_RAW_COLUMNS if c in raw_work.columns and c not in featured.columns]
    if extra_cols:
        display_frame = (
            raw_work[["filter_id", "date"] + extra_cols]
            .drop_duplicates(subset=["filter_id", "date"])
        )
        featured = featured.merge(
            display_frame,
            on=["filter_id", "date"],
            how="left",
            validate="one_to_one",
        )
    return featured


def compute_historical_correlations(commodity_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute historical Pearson correlations between macro/weather/lag features and MoM % change.

    Preserves NaN/None when a column is missing or lacks variance (never substitutes 0.0).
    """
    rows = []
    for col, label in CORR_FEATURE_LABELS:
        val: float | None = None
        if col in commodity_df.columns:
            valid = commodity_df[["mom_pct", col]].dropna()
            if len(valid) >= 3 and valid["mom_pct"].nunique() > 1 and valid[col].nunique() > 1:
                corr_val = valid["mom_pct"].corr(valid[col])
                if pd.notna(corr_val):
                    val = float(corr_val)
        rows.append({"Feature": label, "Correlation (r)": val})

    out = pd.DataFrame(rows)
    out["_sort"] = out["Correlation (r)"].abs().fillna(-1.0)
    out = out.sort_values("_sort", ascending=False).drop(columns=["_sort"])
    return out


def render_historical_and_forecast_chart(
    hist_df: pd.DataFrame,
    forecast_date: pd.Timestamp,
    predicted_price: float | None,
) -> go.Figure:
    """Render actual 12-month historical prices and, only when available, next-month forecast."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=hist_df["date"],
            y=hist_df["price"],
            name="Actual price (CAPMAS)",
            mode="lines+markers",
            line=dict(color=INK, width=2.8, shape="spline", smoothing=0.35),
            marker=dict(size=7, color=INK, line=dict(color="#fff", width=1.5)),
            hovertemplate="<b>%{x|%b %Y}</b><br>Actual Price: <b>%{y:.2f} EGP</b><extra></extra>",
        )
    )

    all_y = list(hist_df["price"].astype(float))
    if predicted_price is not None:
        last_hist_date = pd.Timestamp(hist_df["date"].iloc[-1])
        last_hist_price = float(hist_df["price"].iloc[-1])
        fig.add_trace(
            go.Scatter(
                x=[last_hist_date, forecast_date],
                y=[last_hist_price, predicted_price],
                name="Forecasted price (Next month)",
                mode="lines+markers",
                line=dict(color=ORANGE, width=2.8, dash="dot"),
                marker=dict(size=10, color=ORANGE, line=dict(color="#fff", width=2)),
                hovertemplate=(
                    "<b>%{x|%b %Y}</b><br>"
                    "Forecasted Price: <b>%{y:.2f} EGP</b><extra></extra>"
                ),
            )
        )
        shade_end = forecast_date + pd.DateOffset(days=15)
        fig.add_vrect(
            x0=last_hist_date,
            x1=shade_end,
            fillcolor="rgba(255, 90, 31, 0.10)",
            line_width=0,
            annotation_text="FORECAST",
            annotation_position="top left",
            annotation_font=dict(size=10, color=ORANGE),
        )
        all_y.append(float(predicted_price))

    y_min, y_max = min(all_y), max(all_y)
    pad = max((y_max - y_min) * 0.25, 1.0)

    fig.update_layout(
        margin=dict(l=12, r=12, t=28, b=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title="Month", showgrid=False, tickformat="%b %Y"),
        yaxis=dict(
            title="Price (EGP)",
            range=[max(0.0, y_min - pad), y_max + pad],
            zeroline=False,
        ),
    )
    return style_chart(fig, height=320)


def render_shap_drivers_chart(drivers_df: pd.DataFrame) -> go.Figure:
    """Render horizontal diverging bar chart of SHAP contributions to predicted MoM % change."""
    colors = [ORANGE if v >= 0 else INK for v in drivers_df["Value"]]
    fig = go.Figure(
        go.Bar(
            x=drivers_df["Value"],
            y=drivers_df["Driver"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}%" for v in drivers_df["Value"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Contribution: <b>%{x:+.3f} pp (MoM %)</b><extra></extra>",
        )
    )

    max_abs = max(float(drivers_df["Value"].abs().max()), 0.5)
    bound = max_abs * 1.25

    fig.add_vline(x=0, line_width=1, line_color="#C4C4C8")
    fig.update_layout(
        margin=dict(l=10, r=28, t=12, b=12),
        showlegend=False,
        xaxis=dict(
            title="SHAP contribution to predicted monthly change (MoM % points)",
            range=[-bound, bound],
            zeroline=False,
        ),
        yaxis=dict(title=None, showgrid=False),
    )
    return style_chart(fig, height=320)


# ---------------------------------------------------------------------------
# Page Execution
# ---------------------------------------------------------------------------
raw_df = load_master_data()
if raw_df.empty:
    hero(
        "🔮 AI PRICE FORECASTING",
        "Price <span>Forecast</span>",
        "Forecast next-month food prices and understand the main drivers.",
    )
    st.warning("Dataset not loaded. Please run `python scripts/build_dataset.py` first.")
    st.stop()

model_artifacts = load_model_artifacts()
categories_bundle = model_artifacts if isinstance(model_artifacts, dict) else None
saved_categories = (
    categories_bundle["categories"]
    if categories_bundle and "categories" in categories_bundle
    else None
)

df = prepare_forecast_dataset(raw_df, categories=saved_categories)

all_dates = [pd.Timestamp(d) for d in sorted(df["date"].unique())]
latest_date = all_dates[-1]
next_forecast_date = next_calendar_month(latest_date)

categories_list = ["All categories"] + sorted(df["category_en"].unique().tolist())
all_commodities = sorted(df["filter_en"].unique().tolist())
default_commodity = (
    "Unpacked Wheat Flour 72%"
    if "Unpacked Wheat Flour 72%" in all_commodities
    else all_commodities[0]
)

if "pf_category" not in st.session_state or st.session_state["pf_category"] not in categories_list:
    st.session_state["pf_category"] = "All categories"
if "pf_commodity" not in st.session_state or st.session_state["pf_commodity"] not in all_commodities:
    st.session_state["pf_commodity"] = default_commodity


def _reset_filters() -> None:
    st.session_state["pf_category"] = "All categories"
    st.session_state["pf_commodity"] = default_commodity


active_cat = st.session_state["pf_category"]
if active_cat == "All categories":
    commodity_options = all_commodities
else:
    commodity_options = sorted(
        df.loc[df["category_en"] == active_cat, "filter_en"].unique().tolist()
    )
if st.session_state["pf_commodity"] not in commodity_options:
    st.session_state["pf_commodity"] = commodity_options[0]

# Precompute historical export for the selected commodity
sel_comm_pre = st.session_state["pf_commodity"]
comm_hist_pre = df[df["filter_en"] == sel_comm_pre].sort_values("date")
export_df = comm_hist_pre.tail(12)[["date", "filter_en", "category_en", "price", "mom_pct"]].copy()
export_df["record_type"] = "Historical (CAPMAS)"

# 1. Header
page_header(
    badge="🔮 AI PRICE FORECASTING",
    title="Price <span>Forecast</span>",
    subtitle="Forecast next-month food prices and understand the main drivers.",
    export_label="Export history",
    export_data=export_df.to_csv(index=False).encode("utf-8"),
    export_filename=f"foodwise_price_history_{sel_comm_pre.lower().replace(' ', '_')}_{latest_date.strftime('%Y_%m')}.csv",
)

# 2. Backend / Model Integration Status Notice
model_loaded = model_artifacts is not None
if not model_loaded:
    st.warning(
        "**Forecasting model unavailable in current runtime.** "
        "`src/predictor.py` (`load_model_artifacts`) could not load `models/best_forecast_model.joblib` "
        "(serialized with an older scikit-learn version than the current environment) and `predict_next_month()` "
        "is still awaiting backend integration. Real historical CAPMAS prices are shown below; forecast, SHAP, "
        "and What-If outputs remain disabled rather than showing placeholder predictions.",
        icon=":material/warning:",
    )
else:
    st.info(
        "Model bundle loaded, while live inference (`predict_next_month`) and SHAP driver attribution "
        "are pending backend completion in `src/predictor.py`.",
        icon=":material/info:",
    )

# 3. Filter Bar (No month selectbox; always targets next calendar month automatically)
with card("pf_filters"):
    f1, f2, f3, f4, f5 = st.columns([1.6, 1.3, 1.2, 1.1, 0.85], vertical_alignment="bottom")
    with f1:
        selected_commodity: str = st.selectbox(
            "Commodity",
            options=commodity_options,
            key="pf_commodity",
        )
    with f2:
        selected_category: str = st.selectbox(
            "Category (optional)",
            options=categories_list,
            key="pf_category",
        )
    with f3:
        st.caption("Target forecast month")
        st.markdown(f"**{next_forecast_date.strftime('%B %Y')}**")
    with f4:
        st.caption("Forecast horizon")
        st.markdown("**1 month ahead**")
    with f5:
        st.button("Reset filters", on_click=_reset_filters, width="stretch")

# Slice historical observations up to latest_date
commodity_full = df[df["filter_en"] == selected_commodity].sort_values("date")
hist_12m = commodity_full.tail(12).copy()

base_row_df = commodity_full.iloc[-1:]
base_row = base_row_df.iloc[0]
current_price = float(base_row["price"])

# Model receives strictly the 15 agreed features; prediction stays disabled while predictor.py is a stub
_model_input_row = base_row_df[MODEL_FEATURES]
_ = predict_next_month(_model_input_row, current_price) if model_loaded else None
prediction_ready = False
pred_price: float | None = None
pred_pct: float | None = None
top_drivers: list[dict] = []

# 4. Section: NEXT-MONTH OUTLOOK
with card("pf_outlook"):
    card_header(
        selected_commodity,
        f"NEXT-MONTH OUTLOOK · Target: {next_forecast_date.strftime('%b %Y')} (from {latest_date.strftime('%b %Y')} baseline)",
        badge="PREDICTION UNAVAILABLE" if not prediction_ready else "MODEL FORECAST",
        badge_variant="orange" if not prediction_ready else "lime",
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    kpi(
        k1,
        "Current Price (EGP)",
        f"{current_price:.2f} EGP",
        f"{latest_date.strftime('%b %Y')} · Latest CAPMAS price",
        INK,
    )
    kpi(
        k2,
        "Forecasted Price (EGP)",
        f"{pred_price:.2f} EGP" if pred_price is not None else "Unavailable",
        (
            f"{next_forecast_date.strftime('%b %Y')} · Reconstructed price"
            if pred_price is not None
            else f"{next_forecast_date.strftime('%b %Y')} · Pending predictor.py"
        ),
        ORANGE if pred_price is not None else INK_2,
    )
    kpi(
        k3,
        "Predicted Monthly Change (MoM %)",
        f"{pred_pct:+.1f}%" if pred_pct is not None else "Unavailable",
        (
            "Compared with current price"
            if pred_pct is not None
            else "Model outputs not connected"
        ),
        ORANGE if pred_pct is not None else INK_2,
    )
    kpi(
        k4,
        "Expected Direction",
        "Pending model" if pred_pct is None else ("↗ Increase" if pred_pct > 0 else "↘ Decrease"),
        "Requires predictor.py inference",
        ORANGE,
    )

# 5. Section: Historical Monthly Prices (actuals only while forecast is unavailable; OOF/backtest hidden)
with card("pf_chart"):
    card_header(
        "Historical Monthly Prices",
        f"{selected_commodity} · Last {len(hist_12m)} months of actual CAPMAS prices (EGP) · Target forecast: {next_forecast_date.strftime('%b %Y')}",
        badge="ACTUAL HISTORY",
        badge_variant="ink",
    )

    if hist_12m.empty:
        st.info("No valid historical price observations found for this commodity.")
    else:
        st.plotly_chart(
            render_historical_and_forecast_chart(
                hist_df=hist_12m,
                forecast_date=next_forecast_date,
                predicted_price=pred_price,
            ),
            width="stretch",
            config={"displayModeBar": False},
        )

        if not prediction_ready:
            st.info(
                f"Next-month forecast point for **{next_forecast_date.strftime('%B %Y')}** is not plotted yet "
                "because live model prediction in `src/predictor.py` is pending. Historical backtest/OOF charts "
                "are also temporarily hidden.",
                icon=":material/info:",
            )

        with st.expander("View historical price values"):
            hist_tbl = hist_12m[["date", "price", "mom_pct"]].copy()
            hist_tbl["Month"] = pd.to_datetime(hist_tbl["date"]).dt.strftime("%b %Y")
            hist_tbl = hist_tbl.rename(
                columns={"price": "Actual Price (EGP)", "mom_pct": "MoM Change (%)"}
            )[["Month", "Actual Price (EGP)", "MoM Change (%)"]]

            st.dataframe(
                hist_tbl,
                hide_index=True,
                width="stretch",
                column_config={
                    "Actual Price (EGP)": st.column_config.NumberColumn(
                        "Actual Price (EGP)", format="%.2f"
                    ),
                    "MoM Change (%)": st.column_config.NumberColumn(
                        "MoM Change (%)", format="%+.1f%%"
                    ),
                },
            )

# 6. Bottom Two-Column Row: Top Factors Affecting Predicted Monthly Change & What-If Simulator
left_col, right_col = st.columns([1.05, 1.0], gap="medium")

with left_col:
    with card("pf_drivers"):
        card_header(
            "Top Factors Affecting Predicted Monthly Change",
            "SHAP explanations quantify feature contributions to predicted MoM % change (not price in EGP).",
            badge="SHAP XAI" if top_drivers else "UNAVAILABLE",
            badge_variant="lime" if top_drivers else "neutral",
        )

        if top_drivers:
            drivers_df = pd.DataFrame(top_drivers)
            st.plotly_chart(
                render_shap_drivers_chart(drivers_df),
                width="stretch",
                config={"displayModeBar": False},
            )
            with st.expander("View SHAP driver values (MoM % points)"):
                display_drivers = drivers_df.sort_values("Value", key=abs, ascending=False).rename(
                    columns={"Value": "SHAP Contribution (MoM % pts)"}
                )
                st.dataframe(
                    display_drivers,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "SHAP Contribution (MoM % pts)": st.column_config.NumberColumn(
                            "SHAP Contribution (MoM % pts)", format="%+.3f"
                        )
                    },
                )
        else:
            st.info(
                "Feature driver attributions are unavailable until `src/predictor.py` connects "
                "`shap.TreeExplainer` to the trained forecasting model.",
                icon=":material/info:",
            )

            with st.expander("View historical macro & weather correlations (reference only)"):
                corr_df = compute_historical_correlations(commodity_full)
                st.dataframe(
                    corr_df,
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Correlation (r)": st.column_config.NumberColumn(
                            "Correlation (r)", format="%+.3f"
                        )
                    },
                )
                st.caption(
                    "Computed from observed monthly data; missing/insufficient pairs remain blank (never zero-filled)."
                )

with right_col:
    with card("pf_simulator"):
        card_header(
            "What-If Simulator",
            "Scenario sensitivity tool (UI preview — pending model feature agreement).",
            badge="TEMPORARILY DISABLED",
            badge_variant="orange",
        )

        st.info(
            "Scenario simulation is temporarily disabled until `src/predictor.py` is implemented and the team "
            "agrees on which of the 15 model features (e.g., `usd_mom_pct`, `headline_inf_lag1`, "
            "`nat_agro_temp_mean`, `nat_heatwave_days_avg`, `nat_cold_days_avg`) the simulator should adjust. "
            "Current observed dataset values are shown below for reference.",
            icon=":material/info:",
        )

        base_usd = float(base_row["usd_sell_end"]) if "usd_sell_end" in base_row and pd.notna(base_row["usd_sell_end"]) else None
        base_inf = float(base_row["headline_inflation_mom"]) if "headline_inflation_mom" in base_row and pd.notna(base_row["headline_inflation_mom"]) else None
        base_temp = float(base_row["nat_temp_anomaly"]) if "nat_temp_anomaly" in base_row and pd.notna(base_row["nat_temp_anomaly"]) else None

        in1, in2, in3 = st.columns(3)
        with in1:
            st.number_input(
                "USD/EGP (Sell End)",
                value=round(base_usd, 2) if base_usd is not None else 0.0,
                disabled=True,
                key="pf_sim_usd_display",
            )
            st.caption(
                f"Latest ({latest_date.strftime('%b %Y')}): {base_usd:.2f} EGP"
                if base_usd is not None
                else "Reference unavailable"
            )
        with in2:
            st.number_input(
                "Headline Inflation (% MoM)",
                value=round(base_inf, 2) if base_inf is not None else 0.0,
                disabled=True,
                key="pf_sim_inf_display",
            )
            st.caption(
                f"Latest: {base_inf:+.2f}% MoM"
                if base_inf is not None
                else "Reference unavailable"
            )
        with in3:
            st.number_input(
                "Temp Anomaly (°C)",
                value=round(base_temp, 2) if base_temp is not None else 0.0,
                disabled=True,
                key="pf_sim_temp_display",
            )
            st.caption(
                f"Latest anomaly: {base_temp:+.2f} °C"
                if base_temp is not None
                else "Reference unavailable"
            )

        st.button("Run Scenario (Disabled)", type="primary", disabled=True, width="stretch")

        st.divider()
        st.markdown("**Scenario results**")
        s1, s2, s3 = st.columns(3)
        s1.metric("Scenario Forecast Price (EGP)", "Unavailable")
        s2.metric("Scenario Monthly Change (MoM %)", "Unavailable")
        s3.metric("Difference from Baseline", "Unavailable")
        st.caption("Disabled until backend inference and What-If input feature mapping are finalized.")

# 7. Methodology & integration expander
with st.expander("Input snapshot & forecast methodology — Available fields & integration status"):
    st.markdown(
        f"""
        - **15 Model Input Features (`src/features.py`)**: `{", ".join(MODEL_FEATURES)}`
        - **Display-Only Raw Columns Merged in UI (`data/processed/master_food_dataset.csv`)**: `{", ".join(DISPLAY_RAW_COLUMNS)}` (merged on `(filter_id, date)` with 1:1 validation; kept separate from the 15 model features).
        - **Automatic Forecast Target**: `{next_forecast_date.strftime('%B %Y')}` (computed directly as the calendar month following the latest dataset observation `{latest_date.strftime('%B %Y')}`).
        - **Pending Backend Deliverables**:
          - `models/best_forecast_model.joblib`: Cannot be unpickled in the current `scikit-learn 1.7.2` environment (serialized with `1.6.1`).
          - `src/predictor.py`: `predict_next_month()` is still a stub and does not yet execute trained inference or `shap.TreeExplainer`.
          - Backtest / OOF chart and What-If scenario execution remain hidden/disabled until the team finalizes predictor integration.
        """
    )

footer()
