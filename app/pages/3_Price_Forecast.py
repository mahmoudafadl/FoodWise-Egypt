"""Price Forecast page for the FoodWise Egypt Streamlit dashboard.

The forecast, risk level, range and drivers are precomputed by src/train_risk.py and read from
models/risk_summary.csv. Only the What-If simulator runs the model live (src/predictor.py).
"""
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
from src import predictor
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
from utils import load_alerts, load_master_data, load_risk_config, load_risk_summary

st.set_page_config(
    page_title="Price Forecast | FoodWise Egypt",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()
render_sidebar()

VOLATILE_CATEGORY = "Vegetables & Fruits"


# ---------------------------------------------------------------------------
# Cached model access (used only by the What-If simulator)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_model_bundle():
    return predictor.load_model_artifacts()


@st.cache_resource(show_spinner=False)
def get_explainer():
    bundle = get_model_bundle()
    return predictor.build_explainer(bundle) if bundle is not None else None


@st.cache_data(show_spinner=False)
def get_latest_rows(_raw_df: pd.DataFrame) -> pd.DataFrame | None:
    """Model features of every item for the latest month (built once, then cached)."""
    bundle = get_model_bundle()
    return predictor.latest_feature_rows(_raw_df, bundle) if bundle is not None else None


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def render_history_and_forecast_chart(
    hist_df: pd.DataFrame,
    forecast_date: pd.Timestamp,
    predicted_price: float | None,
    low_price: float | None,
    high_price: float | None,
) -> go.Figure:
    """Last 12 months of actual prices and, when available, the next-month forecast with its range."""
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
        last_date = pd.Timestamp(hist_df["date"].iloc[-1])
        last_price = float(hist_df["price"].iloc[-1])
        fig.add_trace(
            go.Scatter(
                x=[last_date, forecast_date],
                y=[last_price, predicted_price],
                name="Forecast (next month)",
                mode="lines+markers",
                line=dict(color=ORANGE, width=2.8, dash="dot"),
                marker=dict(size=[0.1, 10], color=ORANGE, line=dict(color="#fff", width=2)),
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=[0, (high_price or predicted_price) - predicted_price],
                    arrayminus=[0, predicted_price - (low_price or predicted_price)],
                    color=ORANGE,
                    thickness=1.6,
                    width=6,
                ),
                hovertemplate="<b>%{x|%b %Y}</b><br>Forecast: <b>%{y:.2f} EGP</b><extra></extra>",
            )
        )
        fig.add_vrect(
            x0=last_date,
            x1=forecast_date + pd.DateOffset(days=15),
            fillcolor="rgba(255, 90, 31, 0.10)",
            line_width=0,
            annotation_text="FORECAST",
            annotation_position="top left",
            annotation_font=dict(size=10, color=ORANGE),
        )
        all_y.extend([predicted_price, low_price or predicted_price, high_price or predicted_price])

    y_min, y_max = min(all_y), max(all_y)
    pad = max((y_max - y_min) * 0.15, 1.0)
    fig.update_layout(
        margin=dict(l=12, r=12, t=28, b=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title="Month", showgrid=False, tickformat="%b %Y"),
        yaxis=dict(title="Price (EGP)", range=[max(0.0, y_min - pad), y_max + pad], zeroline=False),
    )
    return style_chart(fig, height=320)


def render_drivers_chart(drivers_df: pd.DataFrame) -> go.Figure:
    """Horizontal bars: contribution of each driver group to the predicted monthly change (% points)."""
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
    bound = max(float(drivers_df["Value"].abs().max()), 0.5) * 1.25
    fig.add_vline(x=0, line_width=1, line_color="#C4C4C8")
    fig.update_layout(
        margin=dict(l=10, r=28, t=12, b=12),
        showlegend=False,
        xaxis=dict(
            title="Contribution to predicted monthly change (% points)",
            range=[-bound, bound],
            zeroline=False,
        ),
        yaxis=dict(title=None, showgrid=False, autorange="reversed"),
    )
    return style_chart(fig, height=250)


def render_backtest_chart(bt: pd.DataFrame) -> go.Figure:
    """Predicted vs real monthly change for past months (forecasts made by a model that had not seen that month)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=bt["forecast_month"], y=bt["actual_next_change"], name="Real change",
            mode="lines+markers", line=dict(color=INK, width=2.4), marker=dict(size=7),
            hovertemplate="<b>%{x|%b %Y}</b><br>Real: <b>%{y:+.1f}%</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bt["forecast_month"], y=bt["pred_mom_pct"], name="Model forecast",
            mode="lines+markers", line=dict(color=ORANGE, width=2.4, dash="dot"), marker=dict(size=7),
            hovertemplate="<b>%{x|%b %Y}</b><br>Forecast: <b>%{y:+.1f}%</b><extra></extra>",
        )
    )
    fig.add_hline(y=0, line_width=1, line_color="#C4C4C8")
    fig.update_layout(
        margin=dict(l=12, r=12, t=28, b=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title=None, showgrid=False, tickformat="%b %Y"),
        yaxis=dict(title="Monthly change (%)", zeroline=False),
    )
    return style_chart(fig, height=270)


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

summary = load_risk_summary()
alerts = load_alerts()
config = load_risk_config()

latest_date = raw_df["date"].max()
forecast_date = latest_date + pd.DateOffset(months=1)
if not summary.empty:
    forecast_date = pd.Timestamp(summary["forecast_month"].iloc[0])
forecast_label = forecast_date.strftime("%B %Y")

categories_list = ["All categories"] + sorted(raw_df["category_en"].unique().tolist())
all_commodities = sorted(raw_df["filter_en"].unique().tolist())
default_commodity = "Unpacked Wheat Flour 72%" if "Unpacked Wheat Flour 72%" in all_commodities else all_commodities[0]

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
    commodity_options = sorted(raw_df.loc[raw_df["category_en"] == active_cat, "filter_en"].unique().tolist())
if st.session_state["pf_commodity"] not in commodity_options:
    st.session_state["pf_commodity"] = commodity_options[0]

# Data of the selected commodity
sel_name = st.session_state["pf_commodity"]
commodity_full = raw_df[raw_df["filter_en"] == sel_name].sort_values("date").copy()
commodity_full["mom_pct"] = commodity_full["price"].pct_change() * 100.0
hist_12m = commodity_full.tail(12).copy()
current_price = float(commodity_full["price"].iloc[-1])
item_id = int(commodity_full["filter_id"].iloc[-1])
item_category = commodity_full["category_en"].iloc[-1]
item_group = "Veg" if item_category == VOLATILE_CATEGORY else "Other"

item_forecast = summary[summary["filter_en"] == sel_name] if not summary.empty else summary
has_forecast = len(item_forecast) == 1
fc = item_forecast.iloc[0] if has_forecast else None

# 1. Header (export = this item's forecast row, or its history when no forecast file exists)
if has_forecast:
    export_df, export_label, export_name = item_forecast.drop(columns=["explanation"]), "Export forecast", f"foodwise_forecast_{sel_name.lower().replace(' ', '_')}_{forecast_date.strftime('%Y_%m')}.csv"
else:
    export_df = hist_12m[["date", "filter_en", "category_en", "price", "mom_pct"]]
    export_label, export_name = "Export history", f"foodwise_price_history_{sel_name.lower().replace(' ', '_')}_{latest_date.strftime('%Y_%m')}.csv"
page_header(
    badge="🔮 AI PRICE FORECASTING",
    title="Price <span>Forecast</span>",
    subtitle="Forecast next-month food prices and understand the main drivers.",
    export_label=export_label,
    export_data=export_df.to_csv(index=False).encode("utf-8"),
    export_filename=export_name,
)

# 2. Status banner
if has_forecast:
    st.info(
        f"**Forecast for {forecast_label}**, based on official CAPMAS data up to {latest_date.strftime('%B %Y')}. "
        "Forecasts are precomputed for all items (`src/train_risk.py`) and read from `models/risk_summary.csv`. "
        "Only the What-If simulator below runs the model live.",
        icon=":material/info:",
    )
else:
    st.warning(
        "**Forecast files not found.** Run `python -m src.train_risk` to create `models/risk_summary.csv`. "
        "Historical prices are still shown below.",
        icon=":material/warning:",
    )

# 3. Filter bar (the target month is fixed: the month after the last official data)
with card("pf_filters"):
    f1, f2, f3, f4, f5 = st.columns([1.6, 1.3, 1.3, 1.0, 0.85], vertical_alignment="bottom")
    with f1:
        selected_commodity: str = st.selectbox("Commodity", options=commodity_options, key="pf_commodity")
    with f2:
        selected_category: str = st.selectbox("Category (optional)", options=categories_list, key="pf_category")
    with f3:
        st.caption("Forecast target month")
        st.markdown(f"**{forecast_label}**")
    with f4:
        st.caption("Forecast horizon")
        st.markdown("**1 month ahead**")
    with f5:
        st.button("Reset filters", on_click=_reset_filters, width="stretch")

# 4. Next-month outlook
with card("pf_outlook"):
    card_header(
        sel_name,
        f"NEXT-MONTH OUTLOOK · Target: {forecast_label} (from {latest_date.strftime('%b %Y')} baseline)",
        badge=f"FORECAST FOR {forecast_label.upper()}" if has_forecast else "FORECAST UNAVAILABLE",
        badge_variant="lime" if has_forecast else "orange",
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    kpi(k1, "Current Price (EGP)", f"{current_price:.2f} EGP", f"{latest_date.strftime('%b %Y')} · Latest official price", INK)
    if has_forecast:
        level = fc["risk_level"]
        level_rate = config.get("risk_validation_test_periods", {}).get(level, {}).get("surge_rate")
        level_note = f"In past tests a surge followed in {level_rate:.0%} of {level} cases" if level_rate is not None else "Based on the forecast size"
        kpi(k2, "Forecasted Price (EGP)", f"{fc['pred_price']:.2f} EGP",
            f"{forecast_label} · Likely range {fc['range_low_price']:.2f} to {fc['range_high_price']:.2f}", ORANGE)
        kpi(k3, "Predicted Monthly Change (MoM %)", f"{fc['pred_mom_pct']:+.1f}%",
            f"{fc['direction']} · Range {fc['range_low_pct']:+.1f}% to {fc['range_high_pct']:+.1f}%",
            ORANGE if fc["direction"] == "Up" else (LIME if fc["direction"] == "Down" else INK_2))
        kpi(k4, "Price Surge Risk", level, level_note, LIME if level == "Low" else ORANGE)
    else:
        kpi(k2, "Forecasted Price (EGP)", "Unavailable", f"{forecast_label} · Pending risk_summary.csv", INK_2)
        kpi(k3, "Predicted Monthly Change (MoM %)", "Unavailable", "Model outputs not found", INK_2)
        kpi(k4, "Price Surge Risk", "Unavailable", "Model outputs not found", INK_2)

    if has_forecast:
        st.info(fc["explanation"], icon=":material/lightbulb:")
        if bool(fc["unusual_change"]) or bool(fc["strange_month"]):
            parts = []
            if bool(fc["unusual_change"]):
                parts.append(f"this month's price change ({fc['change_this_month']:+.1f}%) is unusual for this item (Z = {fc['z_score']:+.1f})")
            if bool(fc["strange_month"]):
                parts.append("the Isolation Forest flags the recent pattern as strange")
            st.warning("Alert: " + " and ".join(parts) + ".", icon=":material/warning:")

# 5. Historical prices and forecast
with card("pf_chart"):
    card_header(
        "Historical Monthly Prices",
        f"{sel_name} · Last {len(hist_12m)} months of actual CAPMAS prices (EGP) · Forecast: {forecast_label}",
        badge="ACTUAL + FORECAST" if has_forecast else "ACTUAL HISTORY",
        badge_variant="ink",
    )
    st.plotly_chart(
        render_history_and_forecast_chart(
            hist_df=hist_12m,
            forecast_date=forecast_date,
            predicted_price=float(fc["pred_price"]) if has_forecast else None,
            low_price=float(fc["range_low_price"]) if has_forecast else None,
            high_price=float(fc["range_high_price"]) if has_forecast else None,
        ),
        width="stretch",
        config={"displayModeBar": False},
    )
    if has_forecast:
        st.caption("The orange bar is the likely range (80% of past forecast errors fell inside a range of this size). It is a rough guide, not a guarantee.")

    with st.expander("View historical price values"):
        hist_tbl = hist_12m[["date", "price", "mom_pct"]].copy()
        hist_tbl["Month"] = pd.to_datetime(hist_tbl["date"]).dt.strftime("%b %Y")
        hist_tbl = hist_tbl.rename(columns={"price": "Actual Price (EGP)", "mom_pct": "MoM Change (%)"})[
            ["Month", "Actual Price (EGP)", "MoM Change (%)"]
        ]
        st.dataframe(
            hist_tbl,
            hide_index=True,
            width="stretch",
            column_config={
                "Actual Price (EGP)": st.column_config.NumberColumn("Actual Price (EGP)", format="%.2f"),
                "MoM Change (%)": st.column_config.NumberColumn("MoM Change (%)", format="%+.1f%%"),
            },
        )

    with st.expander("How accurate was the model for this item? Backtest (last 12 forecasts)"):
        backtest = pd.DataFrame()
        if not alerts.empty:
            backtest = alerts[(alerts["filter_id"] == item_id) & (alerts["source"] == "backtest")].sort_values("date").tail(12)
        if backtest.empty:
            st.info("No backtest rows are available for this item.")
        else:
            st.plotly_chart(render_backtest_chart(backtest), width="stretch", config={"displayModeBar": False})
            mae = (backtest["actual_next_change"] - backtest["pred_mom_pct"]).abs().mean()
            st.caption(
                f"Average error over these {len(backtest)} months: {mae:.1f} percentage points. "
                "Each forecast was made by a model that had not seen that month (out-of-sample)."
            )

# 6. Drivers and What-If
left_col, right_col = st.columns([1.05, 1.0], gap="medium")

with left_col:
    with card("pf_drivers"):
        card_header(
            "Top Factors Affecting Predicted Monthly Change",
            "SHAP contributions to the predicted MoM % change, grouped into readable drivers.",
            badge="SHAP XAI" if has_forecast else "UNAVAILABLE",
            badge_variant="lime" if has_forecast else "neutral",
        )
        if has_forecast:
            drivers_df = pd.DataFrame(
                [{"Driver": fc[f"driver_{k}"], "Value": float(fc[f"driver_{k}_value"])} for k in (1, 2, 3)]
            )
            st.plotly_chart(render_drivers_chart(drivers_df), width="stretch", config={"displayModeBar": False})
            st.caption(
                "The three largest groups. This explains why the **model** gave this number; "
                "it does not prove why prices will really move."
            )
        else:
            st.info("Driver explanations need `models/risk_summary.csv` (`python -m src.train_risk`).", icon=":material/info:")

with right_col:
    with card("pf_simulator"):
        card_header(
            "What-If Simulator",
            "Change the latest conditions and re-run the model for this item.",
            badge="LIVE MODEL",
            badge_variant="orange",
        )

        # Defaults = latest official values (June 2026). A live API value can be passed here as the default.
        latest_row = raw_df[(raw_df["filter_id"] == item_id) & (raw_df["date"] == latest_date)].iloc[0]
        st.caption(
            f"The model reads four conditions: the monthly USD change, average farm-region temperature, "
            f"heatwave days and cold days. Starting values are the official values for {latest_date.strftime('%B %Y')}."
        )
        in1, in2 = st.columns(2)
        in3, in4 = st.columns(2)
        with in1:
            sim_usd = st.number_input("USD/EGP monthly change (%)", min_value=-30.0, max_value=50.0,
                                      value=round(float(latest_row["usd_mom_pct"]), 2), step=0.5, key="pf_sim_usd")
        with in2:
            sim_temp = st.number_input("Farm-region temperature (°C)", min_value=0.0, max_value=45.0,
                                       value=round(float(latest_row["nat_agro_temp_mean"]), 2), step=0.5, key="pf_sim_temp")
        with in3:
            sim_heat = st.number_input("Heatwave days (35°C+)", min_value=0.0, max_value=31.0,
                                       value=round(float(latest_row["nat_heatwave_days_avg"]), 1), step=1.0, key="pf_sim_heat")
        with in4:
            sim_cold = st.number_input("Cold days (7°C or less)", min_value=0.0, max_value=31.0,
                                       value=round(float(latest_row["nat_cold_days_avg"]), 1), step=1.0, key="pf_sim_cold")

        run = st.button("Run Scenario", type="primary", width="stretch", key="pf_sim_run")
        if run:
            bundle = get_model_bundle()
            rows = get_latest_rows(raw_df) if bundle is not None else None
            if bundle is None or rows is None:
                st.session_state.pop("pf_sim", None)
                st.error("The forecasting model could not be loaded in this environment, so scenarios are unavailable.")
            else:
                try:
                    base_row = rows[rows["filter_id"] == item_id]
                    scenario_row = predictor.apply_scenario(
                        base_row, usd_mom_pct=sim_usd, nat_agro_temp_mean=sim_temp,
                        nat_heatwave_days_avg=sim_heat, nat_cold_days_avg=sim_cold,
                    )
                    explainer = get_explainer()
                    st.session_state["pf_sim"] = {
                        "item": sel_name,
                        "base": predictor.predict_next_month(base_row, current_price, bundle, config, explainer, item_group),
                        "scenario": predictor.predict_next_month(scenario_row, current_price, bundle, config, explainer, item_group),
                    }
                except Exception as exc:        # for example shap is not installed
                    st.session_state.pop("pf_sim", None)
                    st.error(f"The scenario could not be calculated: {exc}")

        st.divider()
        st.markdown("**Scenario results**")
        sim = st.session_state.get("pf_sim")
        if sim and sim["item"] == sel_name:
            base, scen = sim["base"], sim["scenario"]
            diff_pp = scen["predicted_pct_change"] - base["predicted_pct_change"]
            diff_egp = scen["predicted_price"] - base["predicted_price"]
            s1, s2, s3 = st.columns(3)
            s1.metric("Scenario Forecast Price (EGP)", f"{scen['predicted_price']:.2f}")
            s2.metric("Scenario Monthly Change (MoM %)", f"{scen['predicted_pct_change']:+.1f}%")
            s3.metric("Difference from Baseline", f"{diff_pp:+.2f} pts", f"{diff_egp:+.2f} EGP", delta_color="off")
            st.caption(f"Direction: {base['direction']} to {scen['direction']} · Risk: {base['risk_level']} to {scen['risk_level']}")

            labels = predictor.group_labels()
            compare = pd.DataFrame({"Baseline": base["contributions"], "Scenario": scen["contributions"]})
            compare["Change"] = compare["Scenario"] - compare["Baseline"]
            compare.index = [labels.get(i, i) for i in compare.index]
            with st.expander("What changed inside the model (% points)"):
                st.dataframe(compare.round(2), width="stretch")
            if abs(diff_pp) < 0.5:
                st.info("These changes barely move this item's forecast: exchange rate and weather are weak signals in the model.", icon=":material/info:")
        else:
            s1, s2, s3 = st.columns(3)
            s1.metric("Scenario Forecast Price (EGP)", "Run a scenario")
            s2.metric("Scenario Monthly Change (MoM %)", "Run a scenario")
            s3.metric("Difference from Baseline", "Run a scenario")
        st.caption("The baseline is the stored forecast. On average a 5% dollar move shifts a forecast by about 1 point, but by several points for some items.")

# 7. Methodology
with st.expander("Forecast methodology and data flow"):
    st.markdown(
        f"""
        - **Forecast target:** {forecast_label}, one month after the last official CAPMAS data ({latest_date.strftime('%B %Y')}).
        - **Stored results:** `models/risk_summary.csv` (forecast, range, direction, risk, drivers) and `models/alerts.csv` (history for the backtest). They are rebuilt with `python -m src.train_risk` when new data arrives.
        - **Live part:** only the What-If simulator calls the saved model (`src/predictor.py`) for the selected item.
        - **Direction:** Up or Down when the forecast is at least 1 percentage point, otherwise Stable.
        - **Risk level:** based on the size of the forecast, with separate cutoffs for Vegetables & Fruits and other items.
        - **Range:** the 10th to 90th percentile of past out-of-sample errors, separately for vegetables and other items.
        - **Drivers:** SHAP values summed into six groups (seasonality, recent price trend, item identity, weather, inflation, exchange rate).
        """
    )

footer()
