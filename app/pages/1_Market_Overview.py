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

from i18n import build_item_ar_map, cat_label, fmt_month, is_ar, item_label, t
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
from utils import load_alerts, load_master_data

st.set_page_config(
    page_title=t("Market Overview | FoodWise Egypt", "نظرة عامة على السوق | فود وايز مصر"),
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
render_sidebar()
apply_theme()
ar = is_ar()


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
    """Build an equal-weight normalized price index (base = 100 at window start)."""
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
    base_lbl = fmt_month(base_date, short=True)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=series["date"],
            y=series["index_val"],
            name=t(f"Food price index ({base_lbl} = 100)", f"مؤشر أسعار الغذاء ({base_lbl} = 100)"),
            mode="lines+markers",
            line=dict(color=INK, width=3, shape="spline", smoothing=0.6),
            marker=dict(size=9, color=ORANGE, line=dict(color="#fff", width=2)),
            fill="tozeroy",
            fillcolor="rgba(212, 242, 94, 0.35)",
            hovertemplate=(
                "<b>%{x|%b %Y}</b><br>"
                f"{t('Index', 'المؤشر')} ({base_lbl} = 100): "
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
            title=t("Normalized price index", "مؤشر الأسعار القياسي"),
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
    """Heatmap of model-based risk: share of items at Medium or High risk, per category and month."""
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

    x_labels = [fmt_month(pd.Timestamp(dt), short=True) for dt in window_dates]
    y_labels = [
        f"★ {cat_label(cat)}" if (selected_category != "All categories" and cat == selected_category) else cat_label(cat)
        for cat in categories
    ]

    z_vals, text_grid, hover_grid = [], [], []
    for cat in categories:
        cat_disp = cat_label(cat)
        z_row, text_row, hover_row = [], [], []
        for dt in window_dates:
            key = (cat, dt)
            if key in grouped.index:
                g = grouped.loc[key]
                share = float(g["elevated"]) / float(g["items"]) * 100.0
                z_row.append(share)
                text_row.append(f"{share:.0f}%")
                hover_row.append(
                    f"<b>{cat_disp}</b><br>{fmt_month(dt, short=True)}<br>"
                    f"{t('Medium/High risk', 'خطر متوسط/مرتفع')}: <b>{int(g['elevated'])} / {int(g['items'])}</b><br>"
                    f"{t('High', 'مرتفع')}: {int(g['high'])}"
                )
            else:
                z_row.append(np.nan)
                text_row.append("N/A")
                hover_row.append(f"<b>{cat_disp}</b><br>{fmt_month(dt, short=True)}<br>{t('No model forecast', 'لا يوجد توقع')}")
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


def format_movers_table(movers_df: pd.DataFrame, item_ar_map: dict[str, str]) -> pd.DataFrame:
    """Format Top Price Movers columns cleanly for st.dataframe."""
    out = movers_df[["filter_en", "category_en", "price", "mom_pct"]].copy()
    if is_ar():
        out["filter_en"] = out["filter_en"].map(lambda x: item_label(x, item_ar_map))
        out["category_en"] = out["category_en"].map(cat_label)

    def _direction(val: float) -> str:
        if pd.isna(val):
            return "N/A"
        if val > 0.05:
            return t("↑ Rising", "↑ ارتفاع")
        if val < -0.05:
            return t("↓ Falling", "↓ انخفاض")
        return t("• Stable", "• مستقر")

    out["Direction"] = out["mom_pct"].apply(_direction)
    out = out.rename(
        columns={
            "filter_en": t("Commodity", "السلعة"),
            "category_en": t("Category", "الفئة"),
            "price": t("Current Price (EGP)", "السعر الحالي (جنيه)"),
            "mom_pct": t("Monthly Change (%)", "التغير الشهري (%)"),
            "Direction": t("Direction", "الاتجاه"),
        }
    )
    return out


# ---------------------------------------------------------------------------
# Page Execution
# ---------------------------------------------------------------------------
raw_df = load_master_data()
if raw_df.empty:
    hero(
        t("📊 FOOD PRICE INTELLIGENCE", "📊 ذكاء أسعار الغذاء"),
        t("Market <span>Overview</span>", "نظرة عامة على <span>السوق</span>"),
        t("A snapshot of food prices and market conditions in Egypt.", "ملخص شامل لأسعار الغذاء وأوضاع السوق في مصر."),
    )
    st.warning(t("Market dataset is currently unavailable. Please ensure the data pipeline has completed.", "بيانات السوق غير متاحة حالياً."))
    st.stop()

alerts = load_alerts()
has_risk = not alerts.empty
item_ar_map = build_item_ar_map(raw_df)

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

page_header(
    badge=t("📊 FOOD PRICE INTELLIGENCE & EARLY WARNING SYSTEM", "📊 نظام ذكاء أسعار الغذاء والإنذار المبكر"),
    title=t("Market <span>Overview</span>", "نظرة عامة على <span>السوق</span>"),
    subtitle=t("A snapshot of food prices and market conditions in Egypt.", "ملخص شامل لحركة الأسعار وحالة السوق الغذائي في مصر."),
    export_label=t("Export data", "تصدير البيانات"),
    export_data=export_df[export_cols].to_csv(index=False).encode("utf-8"),
    export_filename=f"foodwise_market_overview_{sel_month_preview.strftime('%Y_%m')}.csv",
)

if has_risk:
    st.info(
        t(
            f"CAPMAS & CBE dataset connected ({df['filter_id'].nunique()} commodities, "
            f"{earliest_date.strftime('%b %Y')} – {latest_date.strftime('%b %Y')}). "
            "Risk figures come from the automated next-month forecasting pipeline. "
            f"They are available from {alerts['date'].min().strftime('%b %Y')}; the latest month is the live forecast.",
            f"متصل ببيانات التعبئة والإحصاء والبنك المركزي ({df['filter_id'].nunique()} سلعة، {fmt_month(earliest_date)} – {fmt_month(latest_date)}). "
            f"أرقام المخاطر مبنية على توقعات الشهر التالي من المنظومة الآلية (متاحة من {fmt_month(alerts['date'].min())} حتى التوقع الحالي).",
        ),
        icon=":material/info:",
    )
else:
    st.warning(
        t(
            "Risk forecasts are currently unavailable; historical price statistics remain active below.",
            "توقعات المخاطر غير متاحة حالياً؛ إحصائيات الأسعار التاريخية معروضة بالأسفل.",
        ),
        icon=":material/warning:",
    )

with card("mo_filters"):
    f1, f2, f3, f4, f5 = st.columns([1.3, 1.4, 1.5, 1.1, 0.9], vertical_alignment="bottom")

    with f1:
        selected_date: pd.Timestamp = st.selectbox(
            t("Month", "الشهر"),
            options=date_options,
            format_func=lambda d: fmt_month(d),
            key="mo_month",
        )

    with f2:
        selected_category: str = st.selectbox(
            t("Food category", "الفئة الغذائية"),
            options=categories_list,
            format_func=lambda c: t("All categories", "كل الفئات") if c == "All categories" else cat_label(c),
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
            t("Commodity (optional)", "السلعة (اختياري)"),
            options=commodity_options,
            format_func=lambda x: t("All commodities", "كل السلع") if x == "All commodities" else item_label(x, item_ar_map),
            key="mo_commodity",
        )

    selected_idx = all_dates.index(selected_date)
    prev_date = pd.Timestamp(all_dates[selected_idx - 1]) if selected_idx > 0 else None

    with f4:
        st.caption(t("Compared with", "مقارنةً بشهر"))
        st.markdown(f"**{fmt_month(prev_date) if prev_date is not None else t('No prior month', 'لا يوجد شهر سابق')}**")

    with f5:
        st.button(t("Reset filters", "إعادة الضبط"), key="reset_filters", on_click=_reset_filters, width="stretch")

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
    inc_delta = t(f"{inc_share:.0f}% of matched basket", f"{inc_share:.0f}% من السلة المتطابقة")
else:
    inc_count = 0
    avg_mom_str = "N/A"
    inc_str = f"0 / {n_commodities}"
    inc_delta = t("No prior month", "لا يوجد شهر سابق")

risk_scope = pd.DataFrame()
if has_risk:
    risk_scope = alerts[alerts["date"] == selected_date].copy()
    if selected_category != "All categories":
        risk_scope = risk_scope[risk_scope["category_en"] == selected_category]
    if selected_commodity != "All commodities":
        risk_scope = risk_scope[risk_scope["filter_en"] == selected_commodity]

cat_word = "category" if n_categories == 1 else "categories"

section_header(
    t("The market at a glance", "نظرة سريعة على السوق"),
    t(
        f"{selected_date.strftime('%B %Y')} · CAPMAS master data · Model-based risk",
        f"{fmt_month(selected_date)} · بيانات CAPMAS · مخاطر مبنية على النموذج",
    ),
)

k1, k2, k3, k4 = st.columns(4, gap="medium")
vs_prev = t(f" · vs. {prev_date.strftime('%b %Y')}", f" · مقارنة بـ {fmt_month(prev_date)}") if prev_date is not None else ""

kpi(
    k1,
    t("Avg Food Price Change (MoM)", "متوسط التغير الشهري للأسعار"),
    avg_mom_str,
    t(f"Equal-weight mean · {n_comparable} items", f"متوسط متساوي الأوزان · {n_comparable} سلعة"),
    INK,
    help=t("Equal-weight mean of commodity-level Month-over-Month % changes.", "متوسط نسب التغير الشهرية للسلع داخل النطاق المحدد."),
)
kpi(
    k2,
    t("Commodities Monitored", "السلع قيد المتابعة"),
    n_commodities,
    t(f"{n_categories} {cat_word} in selected scope", f"{n_categories} فئة غذائية في النطاق"),
    LIME,
)
kpi(
    k3,
    t("Commodities with Price Increases", "السلع التي ارتفع سعرها"),
    inc_str,
    f"{inc_delta}{vs_prev}",
    INK_2,
)
if not risk_scope.empty:
    n_high = int((risk_scope["risk_level"] == "High").sum())
    n_medium = int((risk_scope["risk_level"] == "Medium").sum())
    fc_lbl = fmt_month(risk_scope["forecast_month"].iloc[0], short=True)
    kpi(
        k4,
        t("Items at Medium/High Risk", "سلع بمخاطر متوسطة أو مرتفعة"),
        f"{n_high + n_medium} / {len(risk_scope)}",
        t(
            f"High {n_high} · Medium {n_medium} · forecast for {fc_lbl}",
            f"مرتفع {n_high} · متوسط {n_medium} · توقع {fc_lbl}",
        ),
        ORANGE if n_high > 0 else (ORANGE_SOFT if n_medium > 0 else LIME),
    )
else:
    kpi(
        k4,
        t("Items at Medium/High Risk", "سلع بمخاطر متوسطة أو مرتفعة"),
        "N/A",
        t("No model forecast for this month", "لا يوجد توقع لهذا الشهر"),
        INK_2,
    )

index_series, base_date = build_price_index_series(
    df=df,
    selected_date=selected_date,
    category=selected_category,
    commodity=selected_commodity,
)
latest_idx_val = float(index_series["index_val"].iloc[-1]) if not index_series.empty else 100.0
sel_cat_disp = t("All categories", "كل الفئات") if selected_category == "All categories" else cat_label(selected_category)
sel_comm_disp = t("All commodities", "كل السلع") if selected_commodity == "All commodities" else item_label(selected_commodity, item_ar_map)

with card("mo_trend"):
    tr_left, tr_right = st.columns([4, 1.3], vertical_alignment="center")
    with tr_left:
        card_header(
            t("Overall food price trend", "الاتجاه العام لأسعار الغذاء"),
            t(
                f"{sel_cat_disp} · {sel_comm_disp} · Equal-weight normalized price index ({base_date.strftime('%b %Y')} = 100)",
                f"{sel_cat_disp} · {sel_comm_disp} · مؤشر أسعار قياسي متساوي الأوزان ({fmt_month(base_date)} = 100)",
            ),
        )
    with tr_right:
        st.metric(
            label=t("Latest index value", "قيمة المؤشر الأخيرة"),
            value=f"{latest_idx_val:.1f} " + t("pts", "نقطة"),
            delta=f"{latest_idx_val - 100.0:+.1f}% " + t(f"vs. {base_date.strftime('%b %Y')}", f"مقارنة بـ {fmt_month(base_date)}"),
            delta_color="inverse",
        )

    if len(index_series) <= 1:
        st.info(t("Only one month is available up to the selected date; choose a later month to view the multi-month trend.", "يتوفر شهر واحد فقط حتى التاريخ المحدد؛ اختر شهراً أحدث لعرض الاتجاه."))
    else:
        st.plotly_chart(render_trend_chart(index_series, base_date), width="stretch", config={"displayModeBar": False})

    st.caption(
        t(
            f"Each commodity is normalized to {base_date.strftime('%B %Y')} (= 100) before averaging. Raw prices across commodities are never averaged directly.",
            f"يتم توحيد كل سلعة إلى {fmt_month(base_date)} (= 100) قبل حساب المتوسط؛ لا يتم جمع أو حساب متوسط الأسعار الخام مباشرة.",
        )
    )

left_col, right_col = st.columns([1.15, 1.0], gap="medium")

with left_col:
    with card("mo_movers"):
        m_hdr_l, m_hdr_r = st.columns([3.5, 1], vertical_alignment="center")
        with m_hdr_l:
            card_header(
                t("Top Price Movers", "أكبر السلع تحركاً"),
                t(
                    f"Largest absolute monthly changes · {selected_date.strftime('%B %Y')} · EGP",
                    f"أكبر التغيرات الشهرية المطلقة · {fmt_month(selected_date)} · جنيه",
                ),
            )
        with m_hdr_r:
            show_all_movers = st.toggle(t("Show all", "عرض الكل"), value=False, key="mo_show_all_movers")

        if valid_mom.empty:
            st.info(t(f"No prior month is available to compute monthly price movers for {selected_date.strftime('%B %Y')}.", "لا يوجد شهر سابق لحساب التغيرات الشهرية."))
        else:
            sorted_movers = valid_mom.sort_values("abs_mom_pct", ascending=False)
            display_movers = sorted_movers if show_all_movers else sorted_movers.head(6)
            formatted_df = format_movers_table(display_movers, item_ar_map)
            dynamic_height = min(340, 48 + len(formatted_df) * 38)

            price_col = t("Current Price (EGP)", "السعر الحالي (جنيه)")
            mom_col = t("Monthly Change (%)", "التغير الشهري (%)")
            st.dataframe(
                formatted_df,
                hide_index=True,
                width="stretch",
                height=dynamic_height,
                column_config={
                    price_col: st.column_config.NumberColumn(price_col, format="%.2f"),
                    mom_col: st.column_config.NumberColumn(mom_col, format="%+.1f%%"),
                },
            )
            st.caption(
                t(
                    f"Showing {len(display_movers)} of {n_comparable} comparable commodities · Prices in EGP (CAPMAS)",
                    f"عرض {len(display_movers)} من أصل {n_comparable} سلعة · الأسعار بالجنيه المصري (CAPMAS)",
                )
            )

with right_col:
    with card("mo_heatmap"):
        hm_scope_note = (
            t(f"Highlighting {sel_cat_disp} (★)", f"تمييز {sel_cat_disp} (★)")
            if selected_category != "All categories"
            else t("All 8 food categories", "جميع الفئات الغذائية الثماني")
        )
        card_header(
            t("Market Risk Heatmap", "خريطة مخاطر السوق"),
            t(
                f"Share of items at Medium/High risk by month · {hm_scope_note}",
                f"نسبة السلع ذات الخطر المتوسط/المرتفع شهرياً · {hm_scope_note}",
            ),
            badge=t("Model-based", "توقعات النموذج") if has_risk else t("Unavailable", "غير متاح"),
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
                t(
                    "Darker cells mean more items in the category are forecast to rise sharply next month. N/A means no model forecast for that month.",
                    "الخلايا الأدكن تعني زيادة نسبة السلع المتوقع ارتفاعها في الشهر التالي داخل الفئة. N/A تعني عدم توفر توقع لذلك الشهر.",
                )
            )
        else:
            st.info(t("The risk heatmap will appear once risk forecasts are generated by the monthly pipeline.", "ستظهر خريطة المخاطر بعد توليد توقعات المخاطر من المنظومة الشهرية."), icon=":material/info:")

with st.expander(t("Methodology & Data Notes", "منهجية الحساب وملاحظات البيانات")):
    if ar:
        st.markdown(
            f"""
- **مصادر البيانات:** أسعار التجزئة الشهرية الرسمية من الجهاز المركزي للتعبئة العامة والإحصاء (CAPMAS) متكاملة مع مؤشرات البنك المركزي المصري وبيانات الطقس الإقليمي لـ **{df['filter_id'].nunique()} سلعة** عبر **{len(all_dates)} شهراً** ({fmt_month(earliest_date)} – {fmt_month(latest_date)}؛ بيانات رسمية حتى يونيو 2026 ومكملة بالنموذج بعدها).
- **متوسط التغير الشهري (MoM):** المتوسط المتساوي الأوزان للتغيرات الشهرية `(السعر الحالي − السعر السابق) / السعر السابق × 100` داخل النطاق المختار.
- **الاتجاه العام للأسعار (Base = 100):** تُنسب كل سلعة إلى **100** في بداية نافذة الـ 12 شهراً ثم يُحسب المتوسط، لمنع السلع مرتفعة الثمن من السيطرة على المؤشر.
- **أكبر السلع تحركاً:** ترتيب السلع تنازلياً حسب القيمة المطلقة لنسبة التغير الشهري.
- **مستويات الخطر وخريطة المخاطر:** مبنية على توقع النموذج للشهر التالي مقارنةً بالتوقعات التاريخية (**أعلى 10% = مرتفع**، **الـ 20% التالية = متوسط**)، بحدود منفصلة للخضر والفاكهة عن باقي السلع.
            """
        )
    else:
        st.markdown(
            f"""
- **Data Sources:** Official monthly CAPMAS retail food prices harmonized with Central Bank of Egypt (CBE) macroeconomic indicators and Open-Meteo regional weather across **{df['filter_id'].nunique()} commodities** and **{len(all_dates)} months** ({earliest_date.strftime('%b %Y')} – {latest_date.strftime('%b %Y')}; official CAPMAS prices through Jun 2026, model-continued thereafter).
- **Average Food Price Change (MoM):** Equal-weight mean of commodity-level monthly percentage changes `(Current Price − Previous Price) / Previous Price × 100` within the active filters.
- **Overall Food Price Trend:** Each commodity in scope is normalized to **Base = 100** at the start of the 12-month lookback window (`Current Price / Base-Month Price × 100`) and then averaged across commodities, preventing high-priced items from dominating lower-priced essentials.
- **Top Price Movers:** Commodities ranked descending by absolute monthly percentage change (`|MoM %|`).
- **Items at Medium/High Risk & Heatmap:** Derived from the automated next-month forecasting pipeline. Each item's risk level ranks its predicted change against past out-of-sample forecasts (**top 10% = High risk**, **next 20% = Medium risk**), using separate thresholds for *Vegetables & Fruits* versus other food groups. The heatmap shows the share of each category's items at Medium or High risk.
            """
        )

footer(t("FoodWise Egypt • Food Price Intelligence Platform", "فود وايز مصر • منصة ذكاء أسعار الغذاء"))
