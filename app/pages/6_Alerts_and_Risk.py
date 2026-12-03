"""Alerts & Risk page for the FoodWise Egypt Streamlit dashboard.

Reads the files written by src/train_risk.py: models/risk_summary.csv, models/alerts.csv and
models/risk_config.json. Nothing is calculated here.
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
from theme import (
    INK,
    INK_2,
    LIME,
    ORANGE,
    ORANGE_SOFT,
    apply_theme,
    card,
    card_header,
    footer,
    hero,
    kpi,
    page_header,
    section_header,
    style_chart,
)
from utils import load_alerts, load_risk_config, load_risk_summary

st.set_page_config(
    page_title="Alerts & Risk | FoodWise Egypt",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()
render_sidebar()

RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def alert_reason(row: pd.Series) -> str:
    """One readable sentence explaining why a row is an alert."""
    parts = []
    if row["risk_level"] in ("High", "Medium"):
        parts.append(f"{row['risk_level']} risk: forecast {row['pred_mom_pct']:+.1f}% next month")
    if bool(row["unusual_change"]):
        parts.append(f"unusual change this month ({row['change_this_month']:+.1f}%, Z = {row['z_score']:+.1f})")
    if bool(row["strange_month"]):
        parts.append("strange recent pattern (Isolation Forest)")
    return "; ".join(parts) if parts else "No alert"


def render_trend_chart(window: pd.DataFrame) -> go.Figure:
    """Monthly number of High and Medium risk signals (forecast made that month)."""
    counts = (
        window[window["risk_level"].isin(["High", "Medium"])]
        .groupby(["date", "risk_level"]).size().unstack(fill_value=0)
        .reindex(sorted(window["date"].unique()), fill_value=0)
    )
    fig = go.Figure()
    for level, color in [("High", ORANGE), ("Medium", ORANGE_SOFT)]:
        values = counts[level] if level in counts else pd.Series(0, index=counts.index)
        fig.add_trace(
            go.Bar(
                x=counts.index, y=values, name=level, marker_color=color,
                hovertemplate="<b>%{x|%b %Y}</b><br>" + level + " signals: <b>%{y}</b><extra></extra>",
            )
        )
    fig.update_layout(
        barmode="stack",
        margin=dict(l=12, r=12, t=28, b=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title="Month the forecast was made", showgrid=False, tickformat="%b %Y"),
        yaxis=dict(title="Items", zeroline=False),
    )
    return style_chart(fig, height=290)


def render_anomaly_chart(item_rows: pd.DataFrame, name: str) -> go.Figure:
    """Price history with markers on months flagged as unusual."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=item_rows["date"], y=item_rows["price"], name=f"{name} (EGP)", mode="lines",
            line=dict(color=INK, width=2.4, shape="spline", smoothing=0.35),
            hovertemplate="<b>%{x|%b %Y}</b><br>Price: <b>%{y:.2f} EGP</b><extra></extra>",
        )
    )
    unusual = item_rows[item_rows["unusual_change"]]
    fig.add_trace(
        go.Scatter(
            x=unusual["date"], y=unusual["price"], name="Unusual change (Z-score)", mode="markers",
            marker=dict(size=11, color=ORANGE, symbol="diamond", line=dict(color="#fff", width=1.5)),
            hovertemplate="<b>%{x|%b %Y}</b><br>Unusual change this month<extra></extra>",
        )
    )
    strange = item_rows[item_rows["strange_month"]]
    fig.add_trace(
        go.Scatter(
            x=strange["date"], y=strange["price"], name="Strange pattern (Isolation Forest)", mode="markers",
            marker=dict(size=10, color=INK, symbol="x", line=dict(color=INK, width=2)),
            hovertemplate="<b>%{x|%b %Y}</b><br>Strange recent pattern<extra></extra>",
        )
    )
    fig.update_layout(
        margin=dict(l=12, r=12, t=24, b=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title="Month", showgrid=False, tickformat="%b %Y"),
        yaxis=dict(title="Price (EGP)", zeroline=False),
    )
    return style_chart(fig, height=290)


# ---------------------------------------------------------------------------
# Page Execution
# ---------------------------------------------------------------------------
alerts = load_alerts()
summary = load_risk_summary()
config = load_risk_config()

if alerts.empty or summary.empty:
    hero(
        "⚠️ ANOMALY & RISK MONITORING",
        "Alerts & <span>Risk</span>",
        "Monitor unusual price movements and food market risk.",
    )
    st.warning("Risk & alert forecasts are currently unavailable. Please ensure the monthly risk pipeline has completed.")
    st.stop()

all_dates = [pd.Timestamp(d) for d in sorted(alerts["date"].unique())]
earliest_date, latest_date = all_dates[0], all_dates[-1]
default_1y_start = next((d for d in all_dates if d >= latest_date - pd.DateOffset(months=11)), earliest_date)

risk_options = ["All risk levels", "High", "Medium", "Low"]
categories_list = ["All categories"] + sorted(alerts["category_en"].unique().tolist())
all_commodities = ["All commodities"] + sorted(alerts["filter_en"].unique().tolist())

if "ar_risk" not in st.session_state or st.session_state["ar_risk"] not in risk_options:
    st.session_state["ar_risk"] = "All risk levels"
if "ar_category" not in st.session_state or st.session_state["ar_category"] not in categories_list:
    st.session_state["ar_category"] = "All categories"
if "ar_commodity" not in st.session_state:
    st.session_state["ar_commodity"] = "All commodities"
if "ar_start" not in st.session_state or st.session_state["ar_start"] not in all_dates:
    st.session_state["ar_start"] = default_1y_start
if "ar_end" not in st.session_state or st.session_state["ar_end"] not in all_dates:
    st.session_state["ar_end"] = latest_date
if "ar_only_alerts" not in st.session_state:
    st.session_state["ar_only_alerts"] = True


def _reset_filters() -> None:
    st.session_state["ar_risk"] = "All risk levels"
    st.session_state["ar_category"] = "All categories"
    st.session_state["ar_commodity"] = "All commodities"
    st.session_state["ar_start"] = default_1y_start
    st.session_state["ar_end"] = latest_date
    st.session_state["ar_only_alerts"] = True


def _sync_manual_dates() -> None:
    if st.session_state["ar_start"] > st.session_state["ar_end"]:
        st.session_state["ar_end"] = st.session_state["ar_start"]


def _month_label(d: pd.Timestamp) -> str:
    return d.strftime("%B %Y") + (" (live forecast)" if d == latest_date else "")


active_cat = st.session_state["ar_category"]
if active_cat == "All categories":
    commodity_options = all_commodities
else:
    commodity_options = ["All commodities"] + sorted(alerts.loc[alerts["category_en"] == active_cat, "filter_en"].unique().tolist())
if st.session_state["ar_commodity"] not in commodity_options:
    st.session_state["ar_commodity"] = "All commodities"

# Snapshot of the selected month (exported by the header button)
exp_snapshot = alerts[alerts["date"] == st.session_state["ar_end"]].copy()
if st.session_state["ar_category"] != "All categories":
    exp_snapshot = exp_snapshot[exp_snapshot["category_en"] == st.session_state["ar_category"]]
if st.session_state["ar_commodity"] != "All commodities":
    exp_snapshot = exp_snapshot[exp_snapshot["filter_en"] == st.session_state["ar_commodity"]]
if st.session_state["ar_risk"] != "All risk levels":
    exp_snapshot = exp_snapshot[exp_snapshot["risk_level"] == st.session_state["ar_risk"]]

# 1. Header
page_header(
    badge="⚠️ ANOMALY & RISK MONITORING",
    title="Alerts & <span>Risk</span>",
    subtitle="Monitor unusual price movements and food market risk.",
    export_label="Export snapshot",
    export_data=exp_snapshot.to_csv(index=False).encode("utf-8"),
    export_filename=f"foodwise_risk_snapshot_{st.session_state['ar_end'].strftime('%Y_%m')}.csv",
)

# 2. Data banner
st.info(
    f"Risk levels come from the model's next-month forecast (separate cutoffs for Vegetables & Fruits and other items). "
    f"Unusual changes use a Z-score against the item's last 12 months, and strange patterns use an Isolation Forest. "
    f"Each row is dated by the month the forecast was made and is about the month after it. History starts in "
    f"{earliest_date.strftime('%B %Y')}; the latest month ({latest_date.strftime('%B %Y')}) is the live forecast for "
    f"{(latest_date + pd.DateOffset(months=1)).strftime('%B %Y')}.",
    icon=":material/info:",
)

# 3. Filter bar
with card("ar_filters"):
    f1, f2, f3, f4, f5, f6 = st.columns([1.15, 1.3, 1.35, 1.25, 1.25, 0.85], vertical_alignment="bottom")
    with f1:
        selected_risk: str = st.selectbox("Risk level", options=risk_options, key="ar_risk")
    with f2:
        selected_category: str = st.selectbox("Category", options=categories_list, key="ar_category")
    with f3:
        selected_commodity: str = st.selectbox("Commodity (optional)", options=commodity_options, key="ar_commodity")
    with f4:
        start_date: pd.Timestamp = st.selectbox("Date range (from)", options=all_dates, format_func=_month_label,
                                                key="ar_start", on_change=_sync_manual_dates)
    with f5:
        end_date: pd.Timestamp = st.selectbox("Date range (to)", options=all_dates, format_func=_month_label,
                                              key="ar_end", on_change=_sync_manual_dates)
    with f6:
        st.button("Reset filters", on_click=_reset_filters, width="stretch")

    c_l, c_r = st.columns([4, 1.6])
    with c_l:
        st.caption("Category, commodity and date filters update the scope below. The snapshot shows the month selected in 'Date range (to)'.")
    with c_r:
        st.caption(f"Snapshot month: {end_date.strftime('%b %Y')}")

# Scope
scoped_window = alerts[(alerts["date"] >= start_date) & (alerts["date"] <= end_date)].copy()
if selected_category != "All categories":
    scoped_window = scoped_window[scoped_window["category_en"] == selected_category]
if selected_commodity != "All commodities":
    scoped_window = scoped_window[scoped_window["filter_en"] == selected_commodity]

snapshot_df = scoped_window[scoped_window["date"] == end_date].copy()
if snapshot_df.empty:
    st.warning("No observations match the selected filters.")
    st.stop()

forecast_about = snapshot_df["forecast_month"].iloc[0]

# 4. Current risk snapshot
section_header(
    "Current risk snapshot",
    f"Forecast made in {end_date.strftime('%B %Y')} for {forecast_about.strftime('%B %Y')} · {snapshot_df['filter_id'].nunique()} commodities in scope",
)

high_snapshot = snapshot_df[snapshot_df["risk_level"] == "High"]
n_active_alerts = len(high_snapshot)
n_anomalies = int(snapshot_df["unusual_change"].sum())
n_attention_cats = int(snapshot_df[snapshot_df["risk_level"].isin(["Medium", "High"])]["category_en"].nunique())
n_scope_cats = int(snapshot_df["category_en"].nunique())

k1, k2, k3, k4 = st.columns(4, gap="medium")
kpi(k1, "Active Alerts", str(n_active_alerts), f"High-risk signals · {end_date.strftime('%b %Y')}", ORANGE if n_active_alerts > 0 else LIME)
kpi(k2, "High-Risk Commodities", str(int(high_snapshot["filter_id"].nunique())), f"of {snapshot_df['filter_id'].nunique()} monitored", ORANGE if n_active_alerts > 0 else LIME)
kpi(k3, "Price Anomalies", str(n_anomalies), "Unusual change this month (|Z| ≥ 2)", INK)
kpi(k4, "Categories Requiring Attention", str(n_attention_cats), f"Medium or High risk · out of {n_scope_cats} categories", INK_2)

# 5. Risk summary
with card("ar_summary"):
    card_header(
        "Risk summary",
        f"Commodity risk distribution for the forecast made in {end_date.strftime('%B %Y')}",
        badge="MODEL RISK",
        badge_variant="lime",
    )
    total_n = max(len(snapshot_df), 1)
    low_n = int((snapshot_df["risk_level"] == "Low").sum())
    med_n = int((snapshot_df["risk_level"] == "Medium").sum())
    high_n = int((snapshot_df["risk_level"] == "High").sum())
    r1, r2, r3 = st.columns(3, gap="medium")
    kpi(r1, "Low Risk", str(low_n), f"{(low_n / total_n) * 100:.0f}% of scope", LIME)
    kpi(r2, "Medium Risk", str(med_n), f"{(med_n / total_n) * 100:.0f}% of scope", ORANGE_SOFT)
    kpi(r3, "High Risk", str(high_n), f"{(high_n / total_n) * 100:.0f}% of scope", ORANGE)
    if high_n == 0:
        st.caption("No item crosses the High cutoff this month. Medium items are the closest to it.")

# 6. Alerts table
with card("ar_table"):
    table_df = snapshot_df.copy()
    if selected_risk != "All risk levels":
        table_df = table_df[table_df["risk_level"] == selected_risk]

    t_l, t_r = st.columns([3.5, 1.5], vertical_alignment="center")
    with t_l:
        card_header(
            "Alerts table",
            f"Alerts and reasons for the forecast made in {end_date.strftime('%B %Y')}",
            badge=f"{len(table_df)} ROWS",
            badge_variant="ink",
        )
    with t_r:
        only_alerts = st.toggle("Only items with an alert", key="ar_only_alerts")
    if only_alerts:
        table_df = table_df[table_df["is_alert"]]

    if table_df.empty:
        st.info("No alerts match the current filters. Turn off 'Only items with an alert' to see every item.")
    else:
        table_df = table_df.assign(_order=table_df["risk_level"].map(RISK_ORDER)).sort_values(["_order", "pred_mom_pct"], ascending=[True, False])
        display_alerts = pd.DataFrame(
            {
                "Commodity": table_df["filter_en"],
                "Category": table_df["category_en"],
                "Current Price (EGP)": table_df["price"],
                "This Month's Change (%)": table_df["change_this_month"],
                "Forecast Next Month (%)": table_df["pred_mom_pct"],
                "Direction": table_df["direction"],
                "Risk Level": table_df["risk_level"],
                "Alert Reason": table_df.apply(alert_reason, axis=1),
                "Forecast Month": table_df["forecast_month"].dt.strftime("%b %Y"),
            }
        )
        st.dataframe(
            display_alerts,
            hide_index=True,
            width="stretch",
            height=400,
            column_config={
                "Current Price (EGP)": st.column_config.NumberColumn(format="%.2f"),
                "This Month's Change (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                "Forecast Next Month (%)": st.column_config.NumberColumn(format="%+.1f%%"),
            },
        )

# 7. Trend + anomaly review
bot_l, bot_r = st.columns([1.0, 1.0], gap="medium")

with bot_l:
    with card("ar_trend"):
        card_header(
            "Risk alert trend",
            "Monthly count of High and Medium risk signals in the selected scope",
            badge="MODEL TREND",
            badge_variant="neutral",
        )
        st.plotly_chart(render_trend_chart(scoped_window), width="stretch", config={"displayModeBar": False})
        st.caption("Past months use out-of-sample forecasts. The cutoffs were calculated on the same forecasts, so treat the counts as descriptive.")

with bot_r:
    with card("ar_anomaly"):
        card_header(
            "Price anomaly review",
            "Price history with months flagged as unusual",
            badge="ANOMALY MARKERS",
            badge_variant="ink",
        )
        review_options = sorted(snapshot_df["filter_en"].unique().tolist())
        review_comm = st.selectbox("Commodity under review", options=review_options, index=0, key="ar_review_comm")
        item_rows = scoped_window[scoped_window["filter_en"] == review_comm].sort_values("date")
        if item_rows.empty:
            st.info("No price observations available for the selected commodity and date range.")
        else:
            st.plotly_chart(render_anomaly_chart(item_rows, review_comm), width="stretch", config={"displayModeBar": False})

# 8. Disclaimer and reliability
st.info(
    "**Use alerts as a review queue, not a conclusion.** A large or unusual price movement can reflect data-quality issues, "
    "seasonality, unit shifts, supply conditions, or macroeconomic shocks. Verify source records before escalation.",
    icon=":material/info:",
)

with st.expander("How reliable are the risk levels?"):
    validation = config.get("risk_validation_test_periods", {})
    if validation:
        thresholds = config.get("surge_threshold_pct", {})
        st.markdown(
            f"Tested on periods the cutoffs were not calibrated on (2023-06 to 2026-05). A **surge** means a price rise of "
            f"{thresholds.get('Veg', 10):.0f}% or more for Vegetables & Fruits and {thresholds.get('Other', 5):.0f}% or more for other items, one month later."
        )
        st.dataframe(
            pd.DataFrame(
                [{"Risk level": lvl, "Forecasts": v["rows"], "Surges that followed": v["surges"], "Surge rate (%)": v["surge_rate"] * 100}
                 for lvl, v in validation.items()]
            ),
            hide_index=True,
            width="stretch",
            column_config={"Surge rate (%)": st.column_config.NumberColumn(format="%.1f%%")},
        )
        st.caption("Surges are rare outside Vegetables & Fruits, and most of those happened in 2023-2024, so the levels for other items are less certain.")
    else:
        st.info("Validation summary is currently unavailable.")

with st.expander("Methodology & Alert Rules"):
    st.markdown(
        """
        - **Automated Risk Pipeline:** Combines historical out-of-sample backtests with the latest live next-month forecast, updated automatically every month when new market data arrive.
        - **Risk Level:** Ranks each commodity's predicted next-month price increase against past out-of-sample forecasts (**top 10% = High risk**, **next 20% = Medium risk**), using separate cutoffs for *Vegetables & Fruits* and other food groups.
        - **Unusual Change (|Z-score| ≥ 2):** Flags when a commodity's monthly price change deviates by at least 2 standard deviations from its previous 12-month average (with a 1-percentage-point floor on standard deviation to avoid false alarms on stable items).
        - **Strange Pattern (Isolation Forest):** Secondary multivariate anomaly signal flagging unusual combinations of recent price change, Z-score, and 6-month volatility (top 5% threshold).
        """
    )

footer()
