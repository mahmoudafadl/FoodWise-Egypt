"""Market Overview page for the FoodWise Egypt Streamlit dashboard."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from utils import load_alerts, load_master_data
from sidebar import render_sidebar
from theme import (
    INK,
    INK_2,
    LIME,
    LIME_SOFT,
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

st.set_page_config(
    page_title="Market Overview | FoodWise Egypt",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()
render_sidebar()


@st.cache_data(show_spinner=False)
def prepare_market_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-commodity previous price, MoM % change, and absolute volatility."""
    df = raw_df.sort_values(["filter_id", "date"]).copy()
    df["prev_price"] = df.groupby("filter_id")["price"].shift(1)
    df["mom_pct"] = df.groupby("filter_id")["price"].pct_change() * 100.0
    df["abs_mom_pct"] = df["mom_pct"].abs()
    return df


def build_price_index_series(
    df: pd.DataFrame,
    selected_date: pd.Timestamp,
    category: str,
    commodity: str,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """
    Build an equal-weight normalized price index (base = 100 at window start).

    Uses a 12-month lookback window (up to 13 monthly points ending at selected_date).
    Each commodity is normalized to its own base-month price before averaging.
    """
    scoped = df[df["date"] <= selected_date].copy()
    if category != "All categories":
        scoped = scoped[scoped["category_en"] == category]
    if commodity != "All commodities":
        scoped = scoped[scoped["filter_en"] == commodity]

    available_dates = sorted(scoped["date"].unique())
    window_dates = available_dates[-13:]
    base_date = pd.Timestamp(window_dates[0])
    window_df = scoped[scoped["date"].isin(window_dates)].copy()

    base_prices = (
        window_df[window_df["date"] == base_date]
        .set_index("filter_id")["price"]
        .to_dict()
    )
    window_df["base_price"] = window_df["filter_id"].map(base_prices)
    window_df = window_df[window_df["base_price"] > 0].copy()
    window_df["index_val"] = (window_df["price"] / window_df["base_price"]) * 100.0

    series = (
        window_df.groupby("date", as_index=False)["index_val"]
        .mean()
        .sort_values("date")
    )
    return series, base_date


def render_trend_chart(series: pd.DataFrame, base_date: pd.Timestamp) -> go.Figure:
    """Create a clean Plotly area/line chart for the equal-weight food price index."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=series["date"],
            y=series["index_val"],
            name=f"Food price index ({base_date.strftime('%b %Y')} = 100)",
            mode="lines+markers",
            line=dict(color=INK, width=3, shape="spline", smoothing=0.6),
            marker=dict(size=9, color=ORANGE, line=dict(color="#fff", width=2)),
            fill="tozeroy",
            fillcolor="rgba(212, 242, 94, 0.35)",
            hovertemplate=(
                "<b>%{x|%b %Y}</b><br>"
                f"Index ({base_date.strftime('%b %Y')} = 100): "
                "<b>%{y:.1f}</b><extra></extra>"
            ),
        )
    )

    y_min = float(series["index_val"].min())
    y_max = float(series["index_val"].max())
    pad = max((y_max - y_min) * 0.25, 2.0)

    fig.update_layout(
        margin=dict(l=12, r=12, t=28, b=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title=None, showgrid=False, tickformat="%b %Y"),
        yaxis=dict(
            title="Normalized price index",
            range=[max(0.0, y_min - pad), y_max + pad],
            zeroline=False,
        ),
    )
    return style_chart(fig, height=300)


def render_risk_heatmap(
    master_dates: list,
    alerts_df: pd.DataFrame,
    selected_date: pd.Timestamp,
    selected_category: str,
) -> go.Figure:
    """
    Heatmap of model-based risk: share of items at Medium or High risk, per category and month.

    Shows the 6 months ending at selected_date. A cell is the forecast made in that month for the next one.
    Months without model forecasts (before the backtest starts) are shown as N/A.
    """
    idx = master_dates.index(selected_date)
    window_dates = master_dates[max(0, idx - 5) : idx + 1]

    scope = alerts_df[alerts_df["date"].isin(window_dates)].copy()
    scope["elevated"] = scope["risk_level"].isin(["Medium", "High"])
    grouped = scope.groupby(["category_en", "date"]).agg(
        items=("filter_id", "nunique"),
        elevated=("elevated", "sum"),
        high=("risk_level", lambda s: int((s == "High").sum())),
    )

    categories = sorted(alerts_df["category_en"].unique(), reverse=True)
    if selected_category != "All categories" and selected_category in categories:
        categories = [c for c in categories if c != selected_category] + [selected_category]

    x_labels = [pd.Timestamp(dt).strftime("%b %Y") for dt in window_dates]
    y_labels = [
        f"★ {cat}" if (selected_category != "All categories" and cat == selected_category) else cat
        for cat in categories
    ]

    z_vals, text_grid, hover_grid = [], [], []
    for cat in categories:
        z_row, text_row, hover_row = [], [], []
        for dt in window_dates:
            key = (cat, dt)
            if key in grouped.index:
                g = grouped.loc[key]
                share = float(g["elevated"]) / float(g["items"]) * 100.0
                z_row.append(share)
                text_row.append(f"{share:.0f}%")
                hover_row.append(
                    f"<b>{cat}</b><br>{pd.Timestamp(dt):%b %Y}<br>"
                    f"Medium/High risk: <b>{int(g['elevated'])} of {int(g['items'])} items</b><br>High: {int(g['high'])}"
                )
            else:
                z_row.append(np.nan)
                text_row.append("N/A")
                hover_row.append(f"<b>{cat}</b><br>{pd.Timestamp(dt):%b %Y}<br>No model forecast")
        z_vals.append(z_row)
        text_grid.append(text_row)
        hover_grid.append(hover_row)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=x_labels,
            y=y_labels,
            zmin=0,
            zmax=100,
            colorscale=[[0.0, LIME_SOFT], [0.5, ORANGE_SOFT], [1.0, ORANGE]],
            showscale=False,
            text=text_grid,
            texttemplate="%{text}",
            textfont=dict(size=11, color=INK),
            customdata=hover_grid,
            hovertemplate="%{customdata}<extra></extra>",
            hoverongaps=False,
            xgap=4,
            ygap=4,
        )
    )

    fig.update_layout(
        margin=dict(l=8, r=8, t=12, b=12),
        xaxis=dict(side="top", showgrid=False),
        yaxis=dict(showgrid=False),
    )
    return style_chart(fig, height=355)


def format_movers_table(movers_df: pd.DataFrame) -> pd.DataFrame:
    """Format Top Price Movers columns cleanly for st.dataframe."""
    out = movers_df[["filter_en", "category_en", "price", "mom_pct"]].copy()

    def _direction(val: float) -> str:
        if pd.isna(val):
            return "N/A"
        if val > 0.05:
            return "↑ Rising"
        if val < -0.05:
            return "↓ Falling"
        return "• Stable"

    out["Direction"] = out["mom_pct"].apply(_direction)
    out = out.rename(
        columns={
            "filter_en": "Commodity",
            "category_en": "Category",
            "price": "Current Price (EGP)",
            "mom_pct": "Monthly Change (%)",
        }
    )
    return out


# ---------------------------------------------------------------------------
# Page Execution
# ---------------------------------------------------------------------------
raw_df = load_master_data()
if raw_df.empty:
    hero("📊 FOOD PRICE INTELLIGENCE", "Market <span>Overview</span>", "A snapshot of food prices and market conditions in Egypt.")
    st.warning("Dataset not loaded. Please run `python scripts/build_dataset.py` first.")
    st.stop()

alerts = load_alerts()
has_risk = not alerts.empty

df = prepare_market_data(raw_df)
all_dates = sorted(df["date"].unique())
latest_date = pd.Timestamp(all_dates[-1])
earliest_date = pd.Timestamp(all_dates[0])
date_options = [pd.Timestamp(d) for d in reversed(all_dates)]
categories_list = ["All categories"] + sorted(df["category_en"].unique().tolist())

if "mo_month" not in st.session_state or st.session_state["mo_month"] not in date_options:
    st.session_state["mo_month"] = latest_date
if "mo_category" not in st.session_state or st.session_state["mo_category"] not in categories_list:
    st.session_state["mo_category"] = "All categories"
if "mo_commodity" not in st.session_state:
    st.session_state["mo_commodity"] = "All commodities"


def _reset_filters() -> None:
    st.session_state["mo_month"] = latest_date
    st.session_state["mo_category"] = "All categories"
    st.session_state["mo_commodity"] = "All commodities"


# Precompute export dataset matching current filter state
sel_month_preview = st.session_state["mo_month"]
sel_cat_preview = st.session_state["mo_category"]
sel_comm_preview = st.session_state["mo_commodity"]

export_df = df[df["date"] == sel_month_preview].copy()
if sel_cat_preview != "All categories":
    export_df = export_df[export_df["category_en"] == sel_cat_preview]
if sel_comm_preview != "All commodities" and sel_comm_preview in export_df["filter_en"].values:
    export_df = export_df[export_df["filter_en"] == sel_comm_preview]
export_cols = ["filter_id", "filter_en", "category_en", "date", "price", "prev_price", "mom_pct", "abs_mom_pct"]
if has_risk:
    month_risk = alerts[alerts["date"] == sel_month_preview][["filter_id", "risk_level"]].rename(columns={"risk_level": "model_risk_level"})
    export_df = export_df.merge(month_risk, on="filter_id", how="left")
    export_cols.append("model_risk_level")

# 1. Header
page_header(
    badge="📊 FOOD PRICE INTELLIGENCE & EARLY WARNING SYSTEM",
    title="Market <span>Overview</span>",
    subtitle="A snapshot of food prices and market conditions in Egypt.",
    export_label="Export data",
    export_data=export_df[export_cols].to_csv(index=False).encode("utf-8"),
    export_filename=f"foodwise_market_overview_{sel_month_preview.strftime('%Y_%m')}.csv",
)

# 2. Data notice
if has_risk:
    st.info(
        f"CAPMAS & CBE dataset connected ({df['filter_id'].nunique()} commodities, "
        f"{earliest_date.strftime('%b %Y')} – {latest_date.strftime('%b %Y')}). "
        "Risk figures come from the model's next-month forecast (`models/alerts.csv`, created by `src/train_risk.py`). "
        f"They are available from {alerts['date'].min().strftime('%b %Y')}; the latest month is the live forecast.",
        icon=":material/info:",
    )
else:
    st.warning(
        "Risk files not found: run `python -m src.train_risk` to create `models/alerts.csv`. "
        "Price statistics below are still available.",
        icon=":material/warning:",
    )

# 3. Filter Bar
with card("mo_filters"):
    f1, f2, f3, f4, f5 = st.columns([1.3, 1.4, 1.5, 1.1, 0.9], vertical_alignment="bottom")

    with f1:
        selected_date: pd.Timestamp = st.selectbox(
            "Month",
            options=date_options,
            format_func=lambda d: d.strftime("%B %Y"),
            key="mo_month",
        )

    with f2:
        selected_category: str = st.selectbox(
            "Food category",
            options=categories_list,
            key="mo_category",
        )

    if selected_category == "All categories":
        commodity_options = ["All commodities"] + sorted(df["filter_en"].unique().tolist())
    else:
        commodity_options = ["All commodities"] + sorted(
            df.loc[df["category_en"] == selected_category, "filter_en"].unique().tolist()
        )

    if st.session_state["mo_commodity"] not in commodity_options:
        st.session_state["mo_commodity"] = "All commodities"

    with f3:
        selected_commodity: str = st.selectbox(
            "Commodity (optional)",
            options=commodity_options,
            key="mo_commodity",
        )

    selected_idx = all_dates.index(selected_date)
    prev_date = pd.Timestamp(all_dates[selected_idx - 1]) if selected_idx > 0 else None

    with f4:
        st.caption("Compared with")
        st.markdown(f"**{prev_date.strftime('%B %Y') if prev_date is not None else 'No prior month'}**")

    with f5:
        st.button("Reset filters", on_click=_reset_filters, width="stretch")

# Filter data for selected scope
month_df = df[df["date"] == selected_date].copy()
if selected_category != "All categories":
    month_df = month_df[month_df["category_en"] == selected_category]
if selected_commodity != "All commodities":
    month_df = month_df[month_df["filter_en"] == selected_commodity]

n_commodities = int(month_df["filter_id"].nunique())
n_categories = int(month_df["category_en"].nunique())
valid_mom = month_df.dropna(subset=["mom_pct"])
n_comparable = len(valid_mom)

if n_comparable > 0:
    avg_mom = float(valid_mom["mom_pct"].mean())
    inc_count = int((valid_mom["mom_pct"] > 0).sum())
    inc_share = (inc_count / n_comparable) * 100.0
    avg_mom_str = f"{avg_mom:+.1f}%"
    inc_str = f"{inc_count} / {n_comparable}"
    inc_delta = f"{inc_share:.0f}% of matched basket"
else:
    inc_count = 0
    inc_share = 0.0
    avg_mom_str = "N/A"
    inc_str = f"0 / {n_commodities}"
    inc_delta = "No prior month"

# Model risk of the scope in the selected month (forecast made that month)
risk_scope = pd.DataFrame()
if has_risk:
    risk_scope = alerts[alerts["date"] == selected_date].copy()
    if selected_category != "All categories":
        risk_scope = risk_scope[risk_scope["category_en"] == selected_category]
    if selected_commodity != "All commodities":
        risk_scope = risk_scope[risk_scope["filter_en"] == selected_commodity]

cat_word = "category" if n_categories == 1 else "categories"

# 4. Section: The market at a glance
section_header(
    "The market at a glance",
    f"{selected_date.strftime('%B %Y')} · CAPMAS master data · Model-based risk",
)

k1, k2, k3, k4 = st.columns(4, gap="medium")
vs_prev = f" · vs. {prev_date.strftime('%b %Y')}" if prev_date is not None else ""

kpi(
    k1,
    "Avg Food Price Change (MoM)",
    avg_mom_str,
    f"Equal-weight mean · {n_comparable} items",
    INK,
    help="Equal-weight mean of commodity-level Month-over-Month % changes in the selected scope.",
)
kpi(
    k2,
    "Commodities Monitored",
    n_commodities,
    f"{n_categories} {cat_word} in selected scope",
    LIME,
    help="Count of unique commodities matching the current filters.",
)
kpi(
    k3,
    "Commodities with Price Increases",
    inc_str,
    f"{inc_delta}{vs_prev}",
    INK_2,
    help="Number of commodities with positive MoM price change compared with the previous month.",
)
if not risk_scope.empty:
    n_high = int((risk_scope["risk_level"] == "High").sum())
    n_medium = int((risk_scope["risk_level"] == "Medium").sum())
    kpi(
        k4,
        "Items at Medium/High Risk",
        f"{n_high + n_medium} / {len(risk_scope)}",
        f"High {n_high} · Medium {n_medium} · forecast for {risk_scope['forecast_month'].iloc[0].strftime('%b %Y')}",
        ORANGE if n_high > 0 else (ORANGE_SOFT if n_medium > 0 else LIME),
        help="Items whose model forecast for the next month crosses the Medium or High risk cutoff.",
    )
else:
    kpi(k4, "Items at Medium/High Risk", "N/A", "No model forecast for this month", INK_2,
        help="Model forecasts exist from June 2019 (out-of-sample backtest) plus the live forecast.")

# 5. Section: Overall food price trend
index_series, base_date = build_price_index_series(
    df=df,
    selected_date=selected_date,
    category=selected_category,
    commodity=selected_commodity,
)
latest_idx_val = float(index_series["index_val"].iloc[-1]) if not index_series.empty else 100.0

with card("mo_trend"):
    tr_left, tr_right = st.columns([4, 1.3], vertical_alignment="center")
    with tr_left:
        card_header(
            "Overall food price trend",
            f"{selected_category} · {selected_commodity} · Equal-weight normalized price index ({base_date.strftime('%b %Y')} = 100)",
        )
    with tr_right:
        st.metric(
            label="Latest index value",
            value=f"{latest_idx_val:.1f} pts",
            delta=f"{latest_idx_val - 100.0:+.1f}% vs. {base_date.strftime('%b %Y')}",
            delta_color="inverse",
        )

    if len(index_series) <= 1:
        st.info("Only one month is available up to the selected date; choose a later month to view the multi-month trend.")
    else:
        st.plotly_chart(
            render_trend_chart(index_series, base_date),
            width="stretch",
            config={"displayModeBar": False},
        )

    st.caption(
        f"Each commodity is normalized to {base_date.strftime('%B %Y')} (= 100) before averaging. "
        "Raw prices across commodities are never averaged directly."
    )

# 6. Section: Bottom two-column row (Top Price Movers + Market Risk Heatmap)
left_col, right_col = st.columns([1.15, 1.0], gap="medium")

with left_col:
    with card("mo_movers"):
        m_hdr_l, m_hdr_r = st.columns([3.5, 1], vertical_alignment="center")
        with m_hdr_l:
            card_header(
                "Top Price Movers",
                f"Largest absolute monthly changes · {selected_date.strftime('%B %Y')} · EGP",
            )
        with m_hdr_r:
            show_all_movers = st.toggle("Show all", value=False, key="mo_show_all_movers")

        if valid_mom.empty:
            st.info(
                f"No prior month is available to compute monthly price movers for {selected_date.strftime('%B %Y')}."
            )
        else:
            sorted_movers = valid_mom.sort_values("abs_mom_pct", ascending=False)
            display_movers = sorted_movers if show_all_movers else sorted_movers.head(6)
            formatted_df = format_movers_table(display_movers)
            dynamic_height = min(340, 48 + len(formatted_df) * 38)

            st.dataframe(
                formatted_df,
                hide_index=True,
                width="stretch",
                height=dynamic_height,
                column_config={
                    "Commodity": st.column_config.TextColumn("Commodity"),
                    "Category": st.column_config.TextColumn("Category"),
                    "Current Price (EGP)": st.column_config.NumberColumn(
                        "Current Price (EGP)", format="%.2f"
                    ),
                    "Monthly Change (%)": st.column_config.NumberColumn(
                        "Monthly Change (%)", format="%+.1f%%"
                    ),
                    "Direction": st.column_config.TextColumn("Direction"),
                },
            )
            st.caption(
                f"Showing {len(display_movers)} of {n_comparable} comparable commodities · Prices in EGP (CAPMAS)"
            )

with right_col:
    with card("mo_heatmap"):
        hm_scope_note = (
            f"Highlighting {selected_category} (★)"
            if selected_category != "All categories"
            else "All 8 food categories"
        )
        card_header(
            "Market Risk Heatmap",
            f"Share of items at Medium/High risk by month (forecast made that month) · {hm_scope_note}",
            badge="Model-based" if has_risk else "Unavailable",
            badge_variant="lime" if has_risk else "neutral",
        )

        if has_risk:
            st.plotly_chart(
                render_risk_heatmap(
                    master_dates=[pd.Timestamp(d) for d in all_dates],
                    alerts_df=alerts,
                    selected_date=selected_date,
                    selected_category=selected_category,
                ),
                width="stretch",
                config={"displayModeBar": False},
            )
            st.caption(
                "Darker cells mean more items in the category are forecast to rise sharply next month. "
                "Past months use out-of-sample forecasts; N/A means no model forecast for that month."
            )
        else:
            st.info("The heatmap needs `models/alerts.csv` (`python -m src.train_risk`).", icon=":material/info:")

# 7. Methodology & dataset fields
with st.expander("How these metrics are calculated — Methodology & dataset fields"):
    st.markdown(
        f"""
- **Data Source (`data/processed/master_food_dataset.csv`)**: Monthly CAPMAS retail food prices (`price`, `filter_id`, `filter_en`, `category_en`, `date`) harmonized with CBE macro indicators and regional weather across **{df['filter_id'].nunique()} commodities** and **{len(all_dates)} months** ({earliest_date.strftime('%b %Y')} – {latest_date.strftime('%b %Y')}; official CAPMAS prices through Jun 2026, model-continued thereafter).
- **Average Food Price Change (MoM)**: Equal-weight mean of commodity-level percentage changes `(price_t - price_{{t-1}}) / price_{{t-1}} * 100` within the active filters.
- **Overall Food Price Trend**: Each commodity in scope is indexed to `100` at the start of the 12-month lookback window (`price_t / price_base * 100`) and then averaged across commodities, preventing high-priced items from dominating low-priced items.
- **Top Price Movers**: Commodities ranked descending by absolute monthly percentage change `|MoM %|`.
- **Items at Medium/High Risk & Heatmap**: From `models/alerts.csv` (built by `src/train_risk.py`). The risk level of an item is based on the model's forecast for the next month, ranked against past out-of-sample forecasts (top 10% = High, next 20% = Medium), with separate cutoffs for Vegetables & Fruits and other items. The heatmap cell is the share of a category's items at Medium or High risk.
        """
    )

footer()
