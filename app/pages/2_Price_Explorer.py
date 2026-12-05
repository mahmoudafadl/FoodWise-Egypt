"""Price Explorer page for the FoodWise Egypt Streamlit dashboard."""
from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from i18n import build_item_ar_map, cat_label, fmt_month, is_ar, item_label, t
from sidebar import render_sidebar
from theme import (
    CHART_PALETTE,
    INK,
    INK_2,
    LIME,
    ORANGE,
    apply_theme,
    card,
    card_header,
    footer,
    hero,
    insight_card,
    kpi,
    page_header,
    section_header,
    style_chart,
)
from utils import load_master_data

st.set_page_config(
    page_title=t("Price Explorer | FoodWise Egypt", "مستكشف الأسعار | فود وايز مصر"),
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)
render_sidebar()
apply_theme()
ar = is_ar()


@st.cache_data(show_spinner=False)
def prepare_explorer_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Sort observations chronologically and compute per-commodity MoM % changes."""
    df = raw_df.sort_values(["filter_id", "date"]).copy()
    df["prev_price"] = df.groupby("filter_id")["price"].shift(1)
    df["mom_pct"] = df.groupby("filter_id")["price"].pct_change() * 100.0
    return df


def render_price_chart(
    plot_df: pd.DataFrame, commodities: list[str], item_ar_map: dict[str, str]
) -> go.Figure:
    """Build a Plotly line chart of historical monthly prices (EGP) for 1–5 commodities."""
    fig = go.Figure()
    unit_lbl = t("EGP", "جنيه")
    for idx, item in enumerate(commodities):
        sub = plot_df[plot_df["filter_en"] == item].sort_values("date")
        if sub.empty:
            continue
        disp = item_label(item, item_ar_map)
        color = CHART_PALETTE[idx % len(CHART_PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["price"],
                name=f"{disp} ({unit_lbl})",
                mode="lines",
                line=dict(color=color, width=2.6, shape="spline", smoothing=0.35),
                hovertemplate=(
                    f"<b>{disp}</b><br>"
                    f"%{{x|%b %Y}}: <b>%{{y:.2f}} {unit_lbl}</b><extra></extra>"
                ),
            )
        )

    fig.update_layout(
        margin=dict(l=12, r=12, t=28, b=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title=None, showgrid=False, tickformat="%b %Y"),
        yaxis=dict(title=t("Price (EGP)", "السعر (جنيه)"), rangemode="tozero", zeroline=False),
    )
    return style_chart(fig, height=340)


def get_macro_highlights(
    df: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> list[dict]:
    """Extract the two largest observed CBE macro shifts within [start_date, end_date]."""
    macro = (
        df[(df["date"] >= start_date) & (df["date"] <= end_date)][
            ["date", "usd_sell_end", "usd_mom_pct", "headline_inflation_mom", "cbe_lending_rate"]
        ]
        .drop_duplicates("date")
        .sort_values("date")
        .copy()
    )
    if macro.empty:
        return []

    macro["fx_abs"] = macro["usd_mom_pct"].abs().fillna(0.0)
    macro["cpi_abs"] = macro["headline_inflation_mom"].abs().fillna(0.0)
    macro["macro_score"] = macro["fx_abs"] + (macro["cpi_abs"] * 3.0)

    top_rows = macro.sort_values("macro_score", ascending=False).head(2).sort_values("date")
    highlights: list[dict] = []
    for _, row in top_rows.iterrows():
        dt = pd.Timestamp(row["date"])
        usd_mom = float(row["usd_mom_pct"]) if pd.notna(row["usd_mom_pct"]) else 0.0
        cpi_mom = float(row["headline_inflation_mom"]) if pd.notna(row["headline_inflation_mom"]) else 0.0
        usd_end = float(row["usd_sell_end"]) if pd.notna(row["usd_sell_end"]) else 0.0
        rate = float(row["cbe_lending_rate"]) if pd.notna(row["cbe_lending_rate"]) else 0.0

        if abs(usd_mom) >= 5.0:
            title = t(f"FX shift: USD/EGP {usd_mom:+.1f}% MoM", f"تحرك بسعر الصرف: الدولار {usd_mom:+.1f}% شهرياً")
        elif abs(cpi_mom) >= 2.0:
            title = t(f"Inflation surge: Headline CPI {cpi_mom:+.1f}% MoM", f"قفزة تضخم: التضخم العام {cpi_mom:+.1f}% شهرياً")
        else:
            title = t(f"Notable macro point: USD/EGP {usd_end:.2f}", f"نقطة اقتصادية بارزة: الدولار {usd_end:.2f} جنيه")

        highlights.append(
            {
                "date_label": fmt_month(dt, short=True),
                "title": title,
                "detail": t(
                    f"Observed CBE indicators — USD/EGP sell close: {usd_end:.2f} EGP "
                    f"({usd_mom:+.1f}% MoM), Headline CPI MoM: {cpi_mom:+.2f}%, "
                    f"CBE lending rate: {rate:.2f}%.",
                    f"مؤشرات البنك المركزي المسجلة — إغلاق الدولار: {usd_end:.2f} جنيه "
                    f"({usd_mom:+.1f}% شهرياً)، التضخم الشهري العام: {cpi_mom:+.2f}%، "
                    f"سعر الإقراض: {rate:.2f}%.",
                ),
            }
        )
    return highlights


# ---------------------------------------------------------------------------
# Page Execution
# ---------------------------------------------------------------------------
raw_df = load_master_data()
if raw_df.empty:
    hero(
        t("📈 HISTORICAL PRICE ANALYSIS", "📈 تحليل الأسعار التاريخية"),
        t("Price <span>Explorer</span>", "مستكشف <span>الأسعار</span>"),
        t("Explore historical prices across Egyptian food commodities.", "استكشف المسار التاريخي لأسعار السلع الغذائية في مصر."),
    )
    st.warning(t("Market dataset is currently unavailable. Please ensure the data pipeline has completed.", "بيانات السوق غير متاحة حالياً."))
    st.stop()

item_ar_map = build_item_ar_map(raw_df)
df = prepare_explorer_data(raw_df)
all_dates = [pd.Timestamp(d) for d in sorted(df["date"].unique())]
earliest_date = all_dates[0]
latest_date = all_dates[-1]
categories_list = ["All categories"] + sorted(df["category_en"].unique().tolist())
all_commodities = sorted(df["filter_en"].unique().tolist())
default_commodity = (
    "Unpacked Wheat Flour 72%"
    if "Unpacked Wheat Flour 72%" in all_commodities
    else all_commodities[0]
)

if "pe_category" not in st.session_state or st.session_state["pe_category"] not in categories_list:
    st.session_state["pe_category"] = "All categories"
if "pe_commodity" not in st.session_state or st.session_state["pe_commodity"] not in all_commodities:
    st.session_state["pe_commodity"] = default_commodity
if "pe_start" not in st.session_state or st.session_state["pe_start"] not in all_dates:
    st.session_state["pe_start"] = earliest_date
if "pe_end" not in st.session_state or st.session_state["pe_end"] not in all_dates:
    st.session_state["pe_end"] = latest_date
if "pe_horizon" not in st.session_state:
    st.session_state["pe_horizon"] = "Full history"
if "pe_compare" not in st.session_state:
    st.session_state["pe_compare"] = False
if "pe_compare_items" not in st.session_state:
    st.session_state["pe_compare_items"] = []


def _reset_filters() -> None:
    st.session_state["pe_category"] = "All categories"
    st.session_state["pe_commodity"] = default_commodity
    st.session_state["pe_start"] = earliest_date
    st.session_state["pe_end"] = latest_date
    st.session_state["pe_horizon"] = "Full history"
    st.session_state["pe_compare"] = False
    st.session_state["pe_compare_items"] = []


def _apply_horizon() -> None:
    horizon = st.session_state.get("pe_horizon")
    end_dt = st.session_state.get("pe_end", latest_date)
    if horizon == "Full history":
        st.session_state["pe_start"] = earliest_date
        st.session_state["pe_end"] = latest_date
    elif horizon == "5 years":
        target_start = end_dt - pd.DateOffset(months=59)
        st.session_state["pe_start"] = next((d for d in all_dates if d >= target_start), earliest_date)
    elif horizon == "1 year":
        target_start = end_dt - pd.DateOffset(months=11)
        st.session_state["pe_start"] = next((d for d in all_dates if d >= target_start), earliest_date)


def _sync_dates_on_manual_change() -> None:
    if st.session_state["pe_start"] > st.session_state["pe_end"]:
        st.session_state["pe_end"] = st.session_state["pe_start"]
    st.session_state["pe_horizon"] = None


active_cat = st.session_state["pe_category"]
if active_cat == "All categories":
    commodity_options = all_commodities
else:
    commodity_options = sorted(df.loc[df["category_en"] == active_cat, "filter_en"].unique().tolist())
if st.session_state["pe_commodity"] not in commodity_options:
    st.session_state["pe_commodity"] = commodity_options[0]

export_commodities = [st.session_state["pe_commodity"]]
if st.session_state["pe_compare"]:
    extra = [c for c in st.session_state["pe_compare_items"] if c != st.session_state["pe_commodity"]]
    export_commodities.extend(extra[:4])

export_df = df[
    (df["filter_en"].isin(export_commodities))
    & (df["date"] >= st.session_state["pe_start"])
    & (df["date"] <= st.session_state["pe_end"])
][
    ["filter_id", "filter_en", "category_en", "date", "price", "prev_price", "mom_pct", "usd_sell_end", "headline_inflation_mom", "cbe_lending_rate"]
].sort_values(["filter_en", "date"])

page_header(
    badge=t("📈 HISTORICAL PRICE ANALYSIS", "📈 تحليل الأسعار التاريخية"),
    title=t("Price <span>Explorer</span>", "مستكشف <span>الأسعار</span>"),
    subtitle=t("Explore historical prices across food commodities.", "تابع المسار التاريخي لأسعار السلع الغذائية وقارن بينها."),
    export_label=t("Export data", "تصدير البيانات"),
    export_data=export_df.to_csv(index=False).encode("utf-8"),
    export_filename=f"foodwise_price_explorer_{st.session_state['pe_start'].strftime('%Y_%m')}_to_{st.session_state['pe_end'].strftime('%Y_%m')}.csv",
)

st.info(
    t(
        f"Connected to the CAPMAS & CBE historical dataset ({df['filter_id'].nunique()} commodities, "
        f"{earliest_date.strftime('%B %Y')} – {latest_date.strftime('%B %Y')}). "
        "Prices are reported as national CAPMAS averages in EGP, and economic highlights reflect "
        "observed Central Bank of Egypt (CBE) macroeconomic shifts.",
        f"متصل ببيانات التعبئة والإحصاء والبنك المركزي ({df['filter_id'].nunique()} سلعة، {fmt_month(earliest_date)} – {fmt_month(latest_date)}). "
        "الأسعار تمثل المتوسطات القومية بالجنيه المصري، وملاحظات السياق الاقتصادي مستخلصة من مؤشرات البنك المركزي المسجلة.",
    ),
    icon=":material/info:",
)

with card("pe_filters"):
    f1, f2, f3, f4, f5 = st.columns([1.5, 1.3, 1.15, 1.15, 0.85], vertical_alignment="bottom")

    with f1:
        selected_commodity: str = st.selectbox(
            t("Commodity", "السلعة"),
            options=commodity_options,
            format_func=lambda x: item_label(x, item_ar_map),
            key="pe_commodity",
        )

    with f2:
        selected_category: str = st.selectbox(
            t("Food category", "الفئة الغذائية"),
            options=categories_list,
            format_func=lambda c: t("All categories", "كل الفئات") if c == "All categories" else cat_label(c),
            key="pe_category",
        )

    with f3:
        start_date: pd.Timestamp = st.selectbox(
            t("Date range (from)", "من شهر"),
            options=all_dates,
            format_func=lambda d: fmt_month(d),
            key="pe_start",
            on_change=_sync_dates_on_manual_change,
        )

    with f4:
        end_date: pd.Timestamp = st.selectbox(
            t("Date range (to)", "إلى شهر"),
            options=all_dates,
            format_func=lambda d: fmt_month(d),
            key="pe_end",
            on_change=_sync_dates_on_manual_change,
        )

    with f5:
        st.button(t("Reset filters", "إعادة الضبط"), key="reset_filters", on_click=_reset_filters, width="stretch")

    c_left, c_right = st.columns([3.5, 1.2], vertical_alignment="center")
    with c_left:
        compare_enabled: bool = st.checkbox(
            t("Compare commodities (up to 5 series, including your selected commodity)", "مقارنة سلع متعددة (حتى 5 سلع مع السلعة المختارة)"),
            key="pe_compare",
        )
    with c_right:
        st.markdown(
            f'<div style="display:inline-flex;align-items:center;gap:0.42rem;color:#6B6B6B;font-size:0.84rem;font-weight:600;">'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#6B6B6B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">'
            f'<rect x="3" y="4" width="18" height="18" rx="3" ry="3"></rect>'
            f'<line x1="16" y1="2" x2="16" y2="6"></line>'
            f'<line x1="8" y1="2" x2="8" y2="6"></line>'
            f'<line x1="3" y1="10" x2="21" y2="10"></line>'
            f'</svg>'
            f'<span>{fmt_month(start_date, short=True)} – {fmt_month(end_date, short=True)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    selected_series = [selected_commodity]
    if compare_enabled:
        compare_pool = [c for c in all_commodities if c != selected_commodity]
        st.session_state["pe_compare_items"] = [
            c for c in st.session_state["pe_compare_items"] if c in compare_pool
        ][:4]
        extra_commodities = st.multiselect(
            t("Additional commodities to compare (max 4)", "سلع إضافية للمقارنة (بحد أقصى 4)"),
            options=compare_pool,
            format_func=lambda x: item_label(x, item_ar_map),
            max_selections=4,
            key="pe_compare_items",
        )
        selected_series.extend(extra_commodities)

chart_df = df[
    (df["filter_en"].isin(selected_series))
    & (df["date"] >= start_date)
    & (df["date"] <= end_date)
].sort_values(["filter_en", "date"])

primary_df = chart_df[chart_df["filter_en"] == selected_commodity].sort_values("date")
sel_disp = item_label(selected_commodity, item_ar_map)

section_header(
    t(f"{sel_disp} at a glance", f"ملخص سعر {sel_disp}"),
    t("Selected period · CAPMAS observations", "الفترة المحددة · بيانات CAPMAS"),
)

if primary_df.empty:
    st.info(t("Select a valid date range to view commodity KPIs.", "اختر نطاقاً زمنياً صحيحاً لعرض المؤشرات."))
else:
    latest_row = primary_df.iloc[-1]
    latest_obs_date = pd.Timestamp(latest_row["date"])
    latest_price = float(latest_row["price"])
    prev_price = latest_row["prev_price"]
    mom_pct = latest_row["mom_pct"]

    commodity_full = df[df["filter_en"] == selected_commodity].sort_values("date")
    prior_rows = commodity_full[commodity_full["date"] < latest_obs_date]
    prev_obs_label = (
        fmt_month(pd.Timestamp(prior_rows.iloc[-1]["date"]), short=True)
        if not prior_rows.empty
        else t("No prior month", "لا يوجد شهر سابق")
    )

    peak_idx = primary_df["price"].idxmax()
    peak_row = primary_df.loc[peak_idx]
    peak_price = float(peak_row["price"])
    peak_date_label = fmt_month(pd.Timestamp(peak_row["date"]), short=True)

    if pd.notna(mom_pct):
        mom_val = float(mom_pct)
        mom_val_str = f"{mom_val:+.1f}%"
        if mom_val > 0.05:
            mom_sub = t("Price Increase · vs. prior month", "ارتفاع السعر · مقارنة بالشهر السابق")
            mom_dot = ORANGE
        elif mom_val < -0.05:
            mom_sub = t("Price Decrease · vs. prior month", "انخفاض السعر · مقارنة بالشهر السابق")
            mom_dot = LIME
        else:
            mom_sub = t("Unchanged · vs. prior month", "ثابت · مقارنة بالشهر السابق")
            mom_dot = INK_2
    else:
        mom_val_str = "N/A"
        mom_sub = t("No prior month", "لا يوجد شهر سابق")
        mom_dot = INK_2

    egp_u = t("EGP", "جنيه")
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    kpi(k1, t("Latest Price", "أحدث سعر"), f"{latest_price:.2f} {egp_u}", f"{fmt_month(latest_obs_date, short=True)} · " + t("Last observation", "أحدث قراءة"), INK)
    kpi(k2, t("Previous Month Price", "سعر الشهر السابق"), f"{float(prev_price):.2f} {egp_u}" if pd.notna(prev_price) else "N/A", f"{prev_obs_label} · " + t("Month before latest", "الشهر السابق"), INK_2)
    kpi(k3, t("Monthly Price Change (%)", "التغير الشهري (%)"), mom_val_str, mom_sub, mom_dot)
    kpi(k4, t("Highest Price in Period", "أعلى سعر في الفترة"), f"{peak_price:.2f} {egp_u}", f"{peak_date_label} · " + t("Peak monthly observation", "أعلى قراءة شهرية"), ORANGE)

horizon_labels = {"Full history": t("Full history", "كامل التاريخ"), "5 years": t("5 years", "5 سنوات"), "1 year": t("1 year", "سنة واحدة")}
with card("pe_chart"):
    ch_l, ch_r = st.columns([3.2, 1.6], vertical_alignment="center")
    with ch_l:
        series_label = (
            sel_disp
            if len(selected_series) == 1
            else t(f"{sel_disp} + {len(selected_series) - 1} comparison(s)", f"{sel_disp} + {len(selected_series) - 1} سلع للمقارنة")
        )
        card_header(
            t("Historical monthly prices", "الأسعار الشهرية التاريخية"),
            f"{series_label} · {fmt_month(start_date, short=True)} – {fmt_month(end_date, short=True)}",
        )
    with ch_r:
        st.segmented_control(
            t("Time window", "النطاق الزمني"),
            options=["Full history", "5 years", "1 year"],
            format_func=lambda opt: horizon_labels.get(opt, opt),
            selection_mode="single",
            key="pe_horizon",
            on_change=_apply_horizon,
            label_visibility="collapsed",
            width="stretch",
        )

    st.caption(t("Hover for monthly details · Drag to zoom", "مرر المؤشر لعرض التفاصيل · اسحب للتكبير"))
    if chart_df.empty:
        st.info(t("No price observations found in the selected date range.", "لا توجد بيانات أسعار في الفترة المحددة."))
    else:
        st.plotly_chart(render_price_chart(chart_df, selected_series, item_ar_map), width="stretch", config={"displayModeBar": False})

    with st.expander(t("View chart data as a table", "عرض بيانات الرسم كجدول")):
        table_df = chart_df[["date", "filter_en", "category_en", "price", "mom_pct", "usd_sell_end"]].copy()
        table_df["date"] = (
            table_df["date"].map(lambda d: fmt_month(d, short=True))
            if ar
            else table_df["date"].dt.strftime("%Y-%m")
        )
        if ar:
            table_df["filter_en"] = table_df["filter_en"].map(lambda x: item_label(x, item_ar_map))
            table_df["category_en"] = table_df["category_en"].map(cat_label)
        p_col = t("Price (EGP)", "السعر (جنيه)")
        m_col = t("MoM Change (%)", "التغير الشهري (%)")
        u_col = t("USD/EGP Sell End", "سعر الدولار (إغلاق)")
        table_df = table_df.rename(
            columns={
                "date": t("Month", "الشهر"),
                "filter_en": t("Commodity", "السلعة"),
                "category_en": t("Category", "الفئة"),
                "price": p_col,
                "mom_pct": m_col,
                "usd_sell_end": u_col,
            }
        )
        st.dataframe(
            table_df,
            hide_index=True,
            width="stretch",
            column_config={
                p_col: st.column_config.NumberColumn(p_col, format="%.2f"),
                m_col: st.column_config.NumberColumn(m_col, format="%+.1f%%"),
                u_col: st.column_config.NumberColumn(u_col, format="%.2f"),
            },
        )

    n_months_in_range = int(primary_df["date"].nunique())
    ft_l, ft_r = st.columns([4, 1])
    with ft_l:
        st.caption(t("Monthly observations in EGP from official CAPMAS & model-continued records.", "قراءات شهرية بالجنيه المصري من بيانات CAPMAS والتكملة الشهرية."))
    with ft_r:
        st.caption(t(f"{n_months_in_range} months", f"{n_months_in_range} شهراً"))

with card("pe_context"):
    card_header(
        t("Economic context & event notes", "السياق الاقتصادي وأبرز التحولات"),
        t("Observed CBE macroeconomic highlights within the selected date range.", "أبرز التحولات المسجلة في مؤشرات البنك المركزي خلال الفترة المختارة."),
        badge=t("CBE MACRO INDICATORS", "مؤشرات البنك المركزي"),
        badge_variant="lime",
    )

    highlights = get_macro_highlights(df, start_date, end_date)
    if not highlights:
        st.info(t("No macroeconomic observations found for the selected date range.", "لا توجد ملاحظات اقتصادية في هذه الفترة."))
    else:
        ec_cols = st.columns(len(highlights), gap="medium")
        accents = [ORANGE, INK]
        for idx, (col, note) in enumerate(zip(ec_cols, highlights), start=1):
            with col:
                insight_card(
                    meta=f"0{idx} · {note['date_label']} · " + t("Observed CBE data", "بيانات البنك المركزي"),
                    title=note["title"],
                    body=note["detail"],
                    accent=accents[(idx - 1) % len(accents)],
                )

    st.caption(
        t(
            "Highlights above summarize observed CBE exchange rate, inflation, and policy-rate movements in the selected period rather than curated news events.",
            "الملخصات أعلاه تعكس أكبر التحركات الفعلية في سعر الصرف والتضخم وأسعار الفائدة خلال الفترة المحددة.",
        )
    )

with st.expander(t("Methodology & Data Notes", "منهجية التحليل وملاحظات البيانات")):
    if ar:
        st.markdown(
            f"""
            - **مصادر البيانات:** أسعار التجزئة الشهرية من CAPMAS مدمجة مع مؤشرات البنك المركزي المصري (سعر صرف الدولار، التضخم العام، وأسعار الفائدة) عبر **{df['filter_id'].nunique()} سلعة** و**{len(all_dates)} شهراً** ({fmt_month(earliest_date)} – {fmt_month(latest_date)}).
            - **التغير الشهري (%):** يُحسب لكل سلعة بالمعادلة `(السعر الحالي − السعر السابق) / السعر السابق × 100` لأحدث قراءة في الفترة المختارة.
            - **مقارنة السلع:** تتيح عرض حتى 5 سلاسل سعرية معاً بالجنيه المصري خلال نفس الفترة الزمنية.
            - **حدود البيانات:** تعكس الأسعار متوسطات قومية بدون عمود وزن موحد (كيلو/لتر)، كما تعتمد بطاقات السياق الاقتصادي على القراءات الرقمية للبنك المركزي.
            """
        )
    else:
        st.markdown(
            f"""
            - **Data Sources:** Official monthly CAPMAS retail food prices merged with Central Bank of Egypt (CBE) macroeconomic indicators (USD/EGP exchange rate, headline inflation, and CBE lending rates) across **{df['filter_id'].nunique()} commodities** and **{len(all_dates)} months** ({earliest_date.strftime('%b %Y')} – {latest_date.strftime('%b %Y')}).
            - **Monthly Price Change (%):** Computed per commodity as `(Current Price − Previous Price) / Previous Price × 100` for the latest observation in the selected period.
            - **Compare Commodities:** Allows overlaying up to 5 commodity price trajectories in EGP over the active date range.
            - **Data Limitations:** Prices represent national monthly CAPMAS averages in EGP without separate per-unit packaging weights (such as kg or liter), and economic highlights summarize observed CBE macroeconomic shifts rather than an external news feed.
            """
        )

footer(t("FoodWise Egypt • Food Price Intelligence Platform", "فود وايز مصر • منصة ذكاء أسعار الغذاء"))
