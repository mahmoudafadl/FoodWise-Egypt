"""Alerts & Risk page for the FoodWise Egypt Streamlit dashboard."""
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
from src.predictor import load_model_artifacts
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
from utils import load_master_data

st.set_page_config(
    page_title="Alerts & Risk | FoodWise Egypt",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()
render_sidebar()


@st.cache_data(show_spinner=False)
def prepare_price_observations(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Sort historical CAPMAS observations and compute observed MoM % price changes."""
    df = raw_df.sort_values(["filter_id", "date"]).copy()
    df["prev_price"] = df.groupby("filter_id")["price"].shift(1)
    df["mom_pct"] = df.groupby("filter_id")["price"].pct_change() * 100.0
    return df


def render_observed_price_chart(comm_window: pd.DataFrame, commodity_name: str) -> go.Figure:
    """Render actual observed CAPMAS monthly prices for the selected commodity."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=comm_window["date"],
            y=comm_window["price"],
            name=f"{commodity_name} (Actual EGP)",
            mode="lines+markers",
            line=dict(color=INK, width=2.6, shape="spline", smoothing=0.35),
            marker=dict(size=6, color=INK),
            hovertemplate="<b>%{x|%b %Y}</b><br>Price: <b>%{y:.2f} EGP</b><extra></extra>",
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
raw_df = load_master_data()
if raw_df.empty:
    hero(
        "⚠️ ANOMALY & RISK MONITORING",
        "Alerts & <span>Risk</span>",
        "Monitor unusual price movements and food market risk.",
    )
    st.warning("Dataset not loaded. Please run `python scripts/build_dataset.py` first.")
    st.stop()

df = prepare_price_observations(raw_df)
model_artifacts = load_model_artifacts()

# Risk classification & anomaly detection outputs are not yet delivered by backend (`src/train_risk.py` / `src/predictor.py`)
risk_columns = ("risk_level", "is_anomaly", "alert_reason")
risk_outputs_available = all(col in df.columns for col in risk_columns)

all_dates = [pd.Timestamp(d) for d in sorted(df["date"].unique())]
earliest_date = all_dates[0]
latest_date = all_dates[-1]
default_1y_start = next(
    (d for d in all_dates if d >= latest_date - pd.DateOffset(months=11)),
    earliest_date,
)

risk_options = ["All risk levels", "High", "Medium", "Low"]
categories_list = ["All categories"] + sorted(df["category_en"].unique().tolist())
all_commodities = ["All commodities"] + sorted(df["filter_en"].unique().tolist())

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


def _reset_filters() -> None:
    st.session_state["ar_risk"] = "All risk levels"
    st.session_state["ar_category"] = "All categories"
    st.session_state["ar_commodity"] = "All commodities"
    st.session_state["ar_start"] = default_1y_start
    st.session_state["ar_end"] = latest_date


def _sync_manual_dates() -> None:
    if st.session_state["ar_start"] > st.session_state["ar_end"]:
        st.session_state["ar_end"] = st.session_state["ar_start"]


active_cat = st.session_state["ar_category"]
if active_cat == "All categories":
    commodity_options = all_commodities
else:
    commodity_options = ["All commodities"] + sorted(
        df.loc[df["category_en"] == active_cat, "filter_en"].unique().tolist()
    )
if st.session_state["ar_commodity"] not in commodity_options:
    st.session_state["ar_commodity"] = "All commodities"

# Precompute filtered latest-month export snapshot without assuming optional risk columns exist
exp_latest = df[df["date"] == st.session_state["ar_end"]].copy()
if st.session_state["ar_category"] != "All categories":
    exp_latest = exp_latest[exp_latest["category_en"] == st.session_state["ar_category"]]
if st.session_state["ar_commodity"] != "All commodities":
    exp_latest = exp_latest[exp_latest["filter_en"] == st.session_state["ar_commodity"]]
if risk_outputs_available and st.session_state["ar_risk"] != "All risk levels":
    exp_latest = exp_latest[exp_latest["risk_level"] == st.session_state["ar_risk"]]

base_export_cols = ["filter_id", "filter_en", "category_en", "date", "price", "prev_price", "mom_pct"]
optional_export_cols = [c for c in ("risk_level", "is_anomaly", "alert_reason") if c in exp_latest.columns]
export_cols = [c for c in base_export_cols + optional_export_cols if c in exp_latest.columns]

# 1. Header
page_header(
    badge="⚠️ ANOMALY & RISK MONITORING",
    title="Alerts & <span>Risk</span>",
    subtitle="Monitor unusual price movements and food market risk.",
    export_label="Export snapshot",
    export_data=exp_latest[export_cols].to_csv(index=False).encode("utf-8"),
    export_filename=f"foodwise_risk_snapshot_{st.session_state['ar_end'].strftime('%Y_%m')}.csv",
)

# 2. Backend Status Banner
if not risk_outputs_available:
    st.warning(
        "**Risk classification and anomaly detection outputs are currently unavailable.** "
        "The risk training pipeline (`src/train_risk.py`) and predictor risk scoring (`src/predictor.py`) "
        "have not been delivered yet, and `data/processed/master_food_dataset.csv` contains no risk labels. "
        "Filters and observed price histories remain active below without generating mock alerts.",
        icon=":material/warning:",
    )

# 3. Filter Bar
with card("ar_filters"):
    f1, f2, f3, f4, f5, f6 = st.columns([1.15, 1.3, 1.35, 1.1, 1.1, 0.85], vertical_alignment="bottom")
    with f1:
        selected_risk: str = st.selectbox(
            "Risk level",
            options=risk_options,
            key="ar_risk",
            disabled=not risk_outputs_available,
        )
    with f2:
        selected_category: str = st.selectbox(
            "Category",
            options=categories_list,
            key="ar_category",
        )
    with f3:
        selected_commodity: str = st.selectbox(
            "Commodity (optional)",
            options=commodity_options,
            key="ar_commodity",
        )
    with f4:
        start_date: pd.Timestamp = st.selectbox(
            "Date range (from)",
            options=all_dates,
            format_func=lambda d: d.strftime("%B %Y"),
            key="ar_start",
            on_change=_sync_manual_dates,
        )
    with f5:
        end_date: pd.Timestamp = st.selectbox(
            "Date range (to)",
            options=all_dates,
            format_func=lambda d: d.strftime("%B %Y"),
            key="ar_end",
            on_change=_sync_manual_dates,
        )
    with f6:
        st.button("Reset filters", on_click=_reset_filters, width="stretch")

    c_l, c_r = st.columns([4, 1.3])
    with c_l:
        st.caption(
            "Category, commodity, and date filters update the scope below. "
            "Risk-level filtering activates once model risk classifications are available."
        )
    with c_r:
        st.caption(f"Snapshot month: {end_date.strftime('%b %Y')}")

# Scope dataframe across selected category, commodity, and date window
scoped_window = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()
if selected_category != "All categories":
    scoped_window = scoped_window[scoped_window["category_en"] == selected_category]
if selected_commodity != "All commodities":
    scoped_window = scoped_window[scoped_window["filter_en"] == selected_commodity]

snapshot_df = scoped_window[scoped_window["date"] == end_date].copy()
if snapshot_df.empty:
    st.warning("No observations match the selected filters.")
    st.stop()

# 4. Section: Current risk snapshot
section_header(
    "Current risk snapshot",
    f"{end_date.strftime('%B %Y')} · {snapshot_df['filter_id'].nunique()} commodities in scope",
)

k1, k2, k3, k4 = st.columns(4, gap="medium")
if risk_outputs_available:
    high_snapshot = snapshot_df[snapshot_df["risk_level"] == "High"]
    n_active_alerts = len(high_snapshot)
    n_high_commodities = int(high_snapshot["filter_id"].nunique())
    n_anomalies = int(snapshot_df["is_anomaly"].fillna(False).sum())
    n_attention_cats = int(
        snapshot_df[snapshot_df["risk_level"].isin(["Medium", "High"])]["category_en"].nunique()
    )
    n_scope_cats = int(snapshot_df["category_en"].nunique())

    kpi(k1, "Active Alerts", str(n_active_alerts), f"High-risk signals · {end_date.strftime('%b %Y')}", ORANGE if n_active_alerts > 0 else LIME)
    kpi(k2, "High-Risk Commodities", str(n_high_commodities), f"of {snapshot_df['filter_id'].nunique()} monitored", ORANGE if n_high_commodities > 0 else LIME)
    kpi(k3, "Price Anomalies", str(n_anomalies), "Model anomaly detections", INK)
    kpi(k4, "Categories Requiring Attention", str(n_attention_cats), f"Out of {n_scope_cats} categories", INK_2)
else:
    kpi(k1, "Active Alerts", "Unavailable", "Pending risk classification model", INK_2)
    kpi(k2, "High-Risk Commodities", "Unavailable", f"{snapshot_df['filter_id'].nunique()} monitored in scope", INK_2)
    kpi(k3, "Price Anomalies", "Unavailable", "Pending anomaly detection model", INK_2)
    kpi(k4, "Categories Requiring Attention", "Unavailable", f"{snapshot_df['category_en'].nunique()} categories in scope", INK_2)

# 5. Section: Risk summary
with card("ar_summary"):
    card_header(
        "Risk summary",
        f"Commodity risk distribution for {end_date.strftime('%B %Y')}",
        badge="UNAVAILABLE" if not risk_outputs_available else "MODEL RISK",
        badge_variant="neutral" if not risk_outputs_available else "lime",
    )

    if risk_outputs_available:
        low_n = int((snapshot_df["risk_level"] == "Low").sum())
        med_n = int((snapshot_df["risk_level"] == "Medium").sum())
        high_n = int((snapshot_df["risk_level"] == "High").sum())
        total_n = max(len(snapshot_df), 1)
        r1, r2, r3 = st.columns(3, gap="medium")
        kpi(r1, "Low Risk", str(low_n), f"{(low_n / total_n) * 100:.0f}% of scope", LIME)
        kpi(r2, "Medium Risk", str(med_n), f"{(med_n / total_n) * 100:.0f}% of scope", ORANGE_SOFT)
        kpi(r3, "High Risk", str(high_n), f"{(high_n / total_n) * 100:.0f}% of scope", ORANGE)
    else:
        st.info(
            "Risk summary distribution is unavailable until `src/train_risk.py` and `src/predictor.py` "
            "deliver risk level classifications (`Low`, `Medium`, `High`).",
            icon=":material/info:",
        )
        r1, r2, r3 = st.columns(3, gap="medium")
        kpi(r1, "Low Risk", "—", "Pending risk model", LIME)
        kpi(r2, "Medium Risk", "—", "Pending risk model", ORANGE_SOFT)
        kpi(r3, "High Risk", "—", "Pending risk model", ORANGE)

# 6. Section: Alerts table
with card("ar_table"):
    card_header(
        "Alerts table",
        f"Latest alerts and anomaly reasons for {end_date.strftime('%B %Y')}",
        badge="UNAVAILABLE" if not risk_outputs_available else f"{len(snapshot_df)} ROWS",
        badge_variant="neutral" if not risk_outputs_available else "ink",
    )

    if risk_outputs_available:
        table_df = snapshot_df.copy()
        if selected_risk != "All risk levels":
            table_df = table_df[table_df["risk_level"] == selected_risk]
        if table_df.empty:
            st.info(f"No commodities match Risk level = '{selected_risk}' in the current scope.")
        else:
            display_alerts = pd.DataFrame(
                {
                    "Commodity": table_df.get("filter_en"),
                    "ID": table_df.get("filter_id"),
                    "Category": table_df.get("category_en"),
                    "Current Price (EGP)": table_df.get("price"),
                    "Monthly Change (%)": table_df.get("mom_pct"),
                    "Risk Level": table_df.get("risk_level"),
                    "Alert Reason": table_df.get("alert_reason"),
                    "Date": table_df["date"].dt.strftime("%b %Y"),
                }
            )
            st.dataframe(display_alerts, hide_index=True, width="stretch", height=400)
    else:
        st.info(
            "No model-generated alerts are available to display. Once the risk & anomaly detection pipeline "
            "(`src/train_risk.py` + `src/predictor.py`) is delivered, flagged commodities and reasons will appear here.",
            icon=":material/info:",
        )

        with st.expander("View latest observed CAPMAS price snapshot (no risk labels)"):
            obs_tbl = snapshot_df.sort_values("filter_en")[
                ["filter_en", "filter_id", "category_en", "price", "mom_pct"]
            ].copy()
            obs_tbl["Date"] = end_date.strftime("%b %Y")
            obs_tbl = obs_tbl.rename(
                columns={
                    "filter_en": "Commodity",
                    "filter_id": "ID",
                    "category_en": "Category",
                    "price": "Current Price (EGP)",
                    "mom_pct": "Observed MoM (%)",
                }
            )
            st.dataframe(
                obs_tbl,
                hide_index=True,
                width="stretch",
                column_config={
                    "Current Price (EGP)": st.column_config.NumberColumn(
                        "Current Price (EGP)", format="%.2f"
                    ),
                    "Observed MoM (%)": st.column_config.NumberColumn(
                        "Observed MoM (%)", format="%+.1f%%"
                    ),
                },
            )

# 7. Bottom Two-Column Row: Risk alert trend + Price anomaly review
bot_l, bot_r = st.columns([1.0, 1.0], gap="medium")

with bot_l:
    with card("ar_trend"):
        card_header(
            "Risk alert trend",
            "Monthly count of model-flagged High-risk signals",
            badge="UNAVAILABLE" if not risk_outputs_available else "MODEL TREND",
            badge_variant="neutral",
        )
        if risk_outputs_available:
            trend_df = (
                scoped_window.assign(is_high=(scoped_window["risk_level"] == "High").astype(int))
                .groupby("date", as_index=False)["is_high"]
                .sum()
                .rename(columns={"is_high": "high_count"})
                .sort_values("date")
            )
            st.dataframe(trend_df, hide_index=True, width="stretch")
        else:
            st.info(
                "Risk alert trend visualization is unavailable until historical risk classifications "
                "are produced by the risk model.",
                icon=":material/info:",
            )

with bot_r:
    with card("ar_anomaly"):
        card_header(
            "Price anomaly review",
            "Observed monthly price series (anomaly markers pending model integration)",
            badge="OBSERVED SERIES",
            badge_variant="ink",
        )

        review_options = sorted(snapshot_df["filter_en"].unique().tolist())
        review_comm = st.selectbox(
            "Commodity under review",
            options=review_options,
            index=0,
            key="ar_review_comm",
        )

        comm_window = scoped_window[scoped_window["filter_en"] == review_comm].sort_values("date")
        if comm_window.empty:
            st.info("No price observations available for the selected commodity and date range.")
        else:
            st.plotly_chart(
                render_observed_price_chart(comm_window, review_comm),
                width="stretch",
                config={"displayModeBar": False},
            )
            if not risk_outputs_available:
                st.caption(
                    "Showing actual CAPMAS monthly prices. Anomaly point highlights will appear once "
                    "Isolation Forest / anomaly detection is implemented in the backend."
                )

# 8. Review Queue Disclaimer & Integration Status Expander
st.info(
    "**Use alerts as a review queue, not a conclusion.** Large or unusual price movements can reflect "
    "data-quality issues, seasonality, unit shifts, supply conditions, or macroeconomic shocks. "
    "Verify source records before escalation.",
    icon=":material/info:",
)

with st.expander("Integration status & pending backend deliverables"):
    st.markdown(
        """
        - **Observed Data Connected (`data/processed/master_food_dataset.csv`)**: Monthly CAPMAS prices across **57 commodities** and **138 months** (Jan 2015 – Jun 2026).
        - **Pending Backend Deliverables**:
          - `src/train_risk.py`: Currently empty; risk classification and Isolation Forest anomaly detection training pipeline is not yet implemented.
          - `src/predictor.py`: Does not yet output per-commodity risk classifications, anomaly flags, or alert reasons.
          - `models/best_forecast_model.joblib`: Could not be loaded in the current `scikit-learn 1.7.2` runtime (serialized with `1.6.1`).
        """
    )

footer()
