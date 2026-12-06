"""Economic Impact page for the FoodWise Egypt Streamlit dashboard."""
from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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
    ORANGE,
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
    page_title=t("Economic Impact | FoodWise Egypt", "التأثير الاقتصادي | فود وايز مصر"),
    page_icon="💱",
    layout="wide",
    initial_sidebar_state="expanded",
)
render_sidebar()
apply_theme()
ar = is_ar()

ECONOMIC_INDICATORS = {
    "USD exchange rate (sell end)": ("usd_sell_end", "EGP/USD", "سعر الدولار (إغلاق الشهر)", "جنيه/دولار"),
    "USD exchange rate (sell mean)": ("usd_sell_mean", "EGP/USD", "سعر الدولار (متوسط الشهر)", "جنيه/دولار"),
    "USD exchange rate (MoM %)": ("usd_mom_pct", "% MoM", "التغير الشهري للدولار (%)", "% شهرياً"),
    "Headline inflation (% MoM)": ("headline_inflation_mom", "% MoM", "التضخم العام (% شهرياً)", "% شهرياً"),
    "Core inflation (% MoM)": ("core_inflation_mom", "% MoM", "التضخم الأساسي (% شهرياً)", "% شهرياً"),
    "Regulated inflation (% MoM)": ("regulated_inflation_mom", "% MoM", "تضخم السلع المحددة إدارياً (%)", "% شهرياً"),
    "Veg & fruit inflation (% MoM)": ("veg_fruit_inflation_mom", "% MoM", "تضخم الخضر والفاكهة (%)", "% شهرياً"),
    "CBE deposit rate (%)": ("cbe_deposit_rate", "%", "سعر الإيداع لليلة واحدة (%)", "%"),
    "CBE lending rate (%)": ("cbe_lending_rate", "%", "سعر الإقراض لليلة واحدة (%)", "%"),
}

HEATMAP_FACTORS = [
    ("price", "Food price", "سعر الغذاء"),
    ("usd_sell_end", "USD exchange rate", "سعر الدولار"),
    ("headline_inflation_mom", "Headline infl.", "التضخم العام"),
    ("core_inflation_mom", "Core infl.", "التضخم الأساسي"),
    ("cbe_deposit_rate", "CBE deposit rate", "سعر الإيداع"),
    ("cbe_lending_rate", "CBE lending rate", "سعر الإقراض"),
]


@st.cache_data(show_spinner=False)
def prepare_economic_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Sort observations and compute per-commodity monthly percentage price changes."""
    df = raw_df.sort_values(["filter_id", "date"]).copy()
    df["price_mom_pct"] = df.groupby("filter_id")["price"].pct_change() * 100.0
    return df


def describe_correlation(r_val: float | None) -> str:
    """Return a concise strength and direction label for Pearson r."""
    if r_val is None or pd.isna(r_val):
        return t("Insufficient variation", "تباين غير كافٍ")
    abs_r = abs(r_val)
    if is_ar():
        direction = "طردية" if r_val >= 0 else "عكسية"
        if abs_r >= 0.7:
            return f"علاقة {direction} قوية"
        if abs_r >= 0.4:
            return f"علاقة {direction} متوسطة"
        if abs_r >= 0.2:
            return f"علاقة {direction} ضعيفة"
        return "علاقة خطية ضعيفة جداً"
    direction = "positive" if r_val >= 0 else "negative"
    if abs_r >= 0.7:
        return f"Strong {direction} relationship"
    if abs_r >= 0.4:
        return f"Moderate {direction} relationship"
    if abs_r >= 0.2:
        return f"Weak {direction} relationship"
    return "Very weak / no linear relationship"


def safe_corr(s1: pd.Series, s2: pd.Series) -> tuple[float | None, int]:
    """Compute Pearson correlation safely, returning (r, n_matched_pairs)."""
    valid = pd.concat([s1, s2], axis=1).dropna()
    n = len(valid)
    if n < 3 or valid.iloc[:, 0].nunique() < 2 or valid.iloc[:, 1].nunique() < 2:
        return None, n
    r = float(valid.iloc[:, 0].corr(valid.iloc[:, 1]))
    return (None if pd.isna(r) else r), n


def render_dual_axis_chart(
    window_df: pd.DataFrame,
    commodity_disp: str,
    indicator_disp: str,
    indicator_col: str,
    indicator_unit_disp: str,
) -> go.Figure:
    """Render a dual-axis Plotly line chart of food price vs. economic indicator levels."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    egp_u = t("EGP", "جنيه")

    fig.add_trace(
        go.Scatter(
            x=window_df["date"],
            y=window_df["price"],
            name=t(f"{commodity_disp} (EGP · Left axis)", f"{commodity_disp} ({egp_u} · المحور الأيسر)"),
            mode="lines",
            line=dict(color=INK, width=2.8, shape="spline", smoothing=0.35),
            hovertemplate=f"<b>{commodity_disp}</b>: %{{y:.2f}} {egp_u}<extra></extra>",
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=window_df["date"],
            y=window_df[indicator_col],
            name=t(f"{indicator_disp} ({indicator_unit_disp} · Right axis)", f"{indicator_disp} ({indicator_unit_disp} · المحور الأيمن)"),
            mode="lines",
            line=dict(color=ORANGE, width=2.4, shape="spline", smoothing=0.35),
            hovertemplate=f"<b>{indicator_disp}</b>: %{{y:.2f}} {indicator_unit_disp}<extra></extra>",
        ),
        secondary_y=True,
    )

    fig.update_layout(
        margin=dict(l=12, r=12, t=28, b=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title=None, showgrid=False, tickformat="%b %Y"),
    )
    style_chart(fig, height=340)
    fig.update_yaxes(title_text=t("Food price (EGP)", "سعر الغذاء (جنيه)"), secondary_y=False)
    fig.update_yaxes(title_text=f"{indicator_disp} ({indicator_unit_disp})", secondary_y=True, showgrid=False)
    return fig


def render_correlation_heatmap(window_df: pd.DataFrame) -> tuple[go.Figure, pd.DataFrame]:
    """Compute and plot a 6x6 Pearson correlation matrix for food price and 5 macro series."""
    cols = [c for c, _, _ in HEATMAP_FACTORS]
    labels = [lbl_ar if is_ar() else lbl_en for _, lbl_en, lbl_ar in HEATMAP_FACTORS]

    corr_mat = window_df[cols].corr(method="pearson")
    z_vals: list[list[float | None]] = []
    text_vals: list[list[str]] = []

    for c_row in cols:
        z_row: list[float | None] = []
        t_row: list[str] = []
        for c_col in cols:
            val = corr_mat.loc[c_row, c_col]
            if pd.isna(val):
                z_row.append(None)
                t_row.append("N/A")
            else:
                z_row.append(float(val))
                t_row.append(f"{val:+.2f}" if c_row != c_col else "1.00")
        z_vals.append(z_row)
        text_vals.append(t_row)

    colorscale = [[0.0, "#FF8A5B"], [0.5, "#F4F4F4"], [1.0, LIME]]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=labels,
            y=labels,
            zmin=-1.0,
            zmax=1.0,
            colorscale=colorscale,
            colorbar=dict(title="r", thickness=12, len=0.8),
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(size=11, color=INK),
            hovertemplate=f"<b>%{{y}}</b> vs. <b>%{{x}}</b><br>{t('Pearson r', 'معامل بيرسون')}: <b>%{{text}}</b><extra></extra>",
            xgap=4,
            ygap=4,
        )
    )
    fig.update_layout(
        margin=dict(l=8, r=8, t=12, b=12),
        yaxis=dict(autorange="reversed", showgrid=False),
        xaxis=dict(showgrid=False),
    )
    style_chart(fig, height=350)

    table_df = corr_mat.copy()
    table_df.index = labels
    table_df.columns = labels
    return fig, table_df


def compute_lag_correlations(
    full_comm_df: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    indicator_col: str,
    max_lag: int = 6,
) -> pd.DataFrame:
    """Compute Pearson r between indicator_{t - lag} and food price MoM % change at t."""
    work = full_comm_df.sort_values("date").copy()
    rows = []
    for lag in range(max_lag + 1):
        work["shifted_ind"] = work[indicator_col].shift(lag)
        sliced = work[(work["date"] >= start_date) & (work["date"] <= end_date)]
        r_val, n_matched = safe_corr(sliced["shifted_ind"], sliced["price_mom_pct"])
        rows.append({"Lag (months)": lag, "Pearson r": r_val, "Matched months (n)": n_matched})
    return pd.DataFrame(rows)


def select_best_lag(lag_df: pd.DataFrame, fallback: int = 2) -> int:
    """Return the lag with the highest valid |Pearson r|, or `fallback` if all are invalid."""
    if lag_df.empty or "Pearson r" not in lag_df.columns:
        return fallback
    r_num = pd.to_numeric(lag_df["Pearson r"], errors="coerce")
    valid_idx = r_num.dropna().index
    if len(valid_idx) == 0:
        return fallback
    best_idx = r_num.loc[valid_idx].abs().idxmax()
    return int(lag_df.loc[best_idx, "Lag (months)"])


def render_lag_chart(lag_df: pd.DataFrame, selected_lag: int) -> go.Figure:
    """Render a Plotly bar chart of lag correlations (0–6 months), highlighting selected_lag."""
    y_vals = [0.0 if pd.isna(v) else float(v) for v in lag_df["Pearson r"]]
    colors = [ORANGE if int(lag) == selected_lag else "#C8C8CC" for lag in lag_df["Lag (months)"]]
    labels = [f"{v:+.2f}" if pd.notna(v) else "N/A" for v in lag_df["Pearson r"]]

    fig = go.Figure(
        go.Bar(
            x=lag_df["Lag (months)"],
            y=y_vals,
            marker_color=colors,
            text=labels,
            textposition="outside",
            customdata=lag_df["Matched months (n)"],
            hovertemplate=(
                f"<b>{t('Lag', 'تأخر')} %{{x}} {t('month(s)', 'شهر')}</b><br>"
                f"{t('Pearson r', 'معامل الارتباط')}: <b>%{{text}}</b><br>"
                f"{t('Matched months', 'الأشهر المتطابقة')}: %{{customdata}}<extra></extra>"
            ),
        )
    )
    fig.add_hline(y=0, line_width=1, line_color="#C4C4C8")
    fig.update_layout(
        margin=dict(l=12, r=12, t=20, b=12),
        showlegend=False,
        xaxis=dict(title=t("Indicator lead (months)", "أسبقية المؤشر (بالأشهر)"), tickmode="array", tickvals=list(range(7)), showgrid=False),
        yaxis=dict(title=t("Pearson r", "معامل بيرسون r"), range=[-1.05, 1.05], zeroline=False),
    )
    return style_chart(fig, height=280)


# ---------------------------------------------------------------------------
# Page Execution
# ---------------------------------------------------------------------------
raw_df = load_master_data()
if raw_df.empty:
    hero(
        t("💹 MACROECONOMIC DRIVERS", "💹 المحركات الاقتصادية"),
        t("Economic <span>Impact</span>", "التأثير <span>الاقتصادي</span>"),
        t("Understand how macroeconomic conditions relate to food prices.", "افهم علاقة الظروف الاقتصادية الكلية بأسعار الغذاء في مصر."),
    )
    st.warning(t("Market dataset is currently unavailable. Please ensure the data pipeline has completed.", "بيانات السوق غير متاحة حالياً."))
    st.stop()

item_ar_map = build_item_ar_map(raw_df)
df = prepare_economic_data(raw_df)
all_dates = [pd.Timestamp(d) for d in sorted(df["date"].unique())]
earliest_date = all_dates[0]
latest_date = all_dates[-1]
default_5y_start = next((d for d in all_dates if d >= latest_date - pd.DateOffset(months=59)), earliest_date)

categories_list = ["All categories"] + sorted(df["category_en"].unique().tolist())
all_commodities = sorted(df["filter_en"].unique().tolist())
default_commodity = "Unpacked Wheat Flour 72%" if "Unpacked Wheat Flour 72%" in all_commodities else all_commodities[0]
indicator_options = list(ECONOMIC_INDICATORS.keys())

if "ei_category" not in st.session_state or st.session_state["ei_category"] not in categories_list:
    st.session_state["ei_category"] = "All categories"
if "ei_commodity" not in st.session_state or st.session_state["ei_commodity"] not in all_commodities:
    st.session_state["ei_commodity"] = default_commodity
if "ei_indicator" not in st.session_state or st.session_state["ei_indicator"] not in indicator_options:
    st.session_state["ei_indicator"] = indicator_options[0]
if "ei_start" not in st.session_state or st.session_state["ei_start"] not in all_dates:
    st.session_state["ei_start"] = default_5y_start
if "ei_end" not in st.session_state or st.session_state["ei_end"] not in all_dates:
    st.session_state["ei_end"] = latest_date
if "ei_horizon" not in st.session_state:
    st.session_state["ei_horizon"] = "5 years"
def _coerce_lag(val: object) -> int:
    """Safely parse integer lag (0..6) even if a formatted label like '2 شهر' lingered in state."""
    if isinstance(val, int) and val in range(7):
        return val
    if isinstance(val, str):
        head = val.strip().split()[0] if val.strip() else ""
        if head.isdigit() and int(head) in range(7):
            return int(head)
    return 2


if "ei_lag" in st.session_state:
    st.session_state["ei_lag"] = _coerce_lag(st.session_state["ei_lag"])


def _reset_filters() -> None:
    st.session_state["ei_category"] = "All categories"
    st.session_state["ei_commodity"] = default_commodity
    st.session_state["ei_indicator"] = indicator_options[0]
    st.session_state["ei_start"] = default_5y_start
    st.session_state["ei_end"] = latest_date
    st.session_state["ei_horizon"] = "5 years"
    st.session_state.pop("ei_lag", None)
    st.session_state.pop("ei_lag_context", None)


def _apply_horizon() -> None:
    horizon = st.session_state.get("ei_horizon")
    end_dt = st.session_state.get("ei_end", latest_date)
    if horizon == "Full history":
        st.session_state["ei_start"] = earliest_date
        st.session_state["ei_end"] = latest_date
    elif horizon == "5 years":
        target_start = end_dt - pd.DateOffset(months=59)
        st.session_state["ei_start"] = next((d for d in all_dates if d >= target_start), earliest_date)
    elif horizon == "1 year":
        target_start = end_dt - pd.DateOffset(months=11)
        st.session_state["ei_start"] = next((d for d in all_dates if d >= target_start), earliest_date)


def _sync_manual_dates() -> None:
    if st.session_state["ei_start"] > st.session_state["ei_end"]:
        st.session_state["ei_end"] = st.session_state["ei_start"]
    st.session_state["ei_horizon"] = None


active_cat = st.session_state["ei_category"]
if active_cat == "All categories":
    commodity_options = all_commodities
else:
    commodity_options = sorted(df.loc[df["category_en"] == active_cat, "filter_en"].unique().tolist())
if st.session_state["ei_commodity"] not in commodity_options:
    st.session_state["ei_commodity"] = commodity_options[0]

export_df = df[
    (df["filter_en"] == st.session_state["ei_commodity"])
    & (df["date"] >= st.session_state["ei_start"])
    & (df["date"] <= st.session_state["ei_end"])
].sort_values("date")

page_header(
    badge=t("💹 MACROECONOMIC DRIVERS", "💹 المحركات الاقتصادية"),
    title=t("Economic <span>Impact</span>", "التأثير <span>الاقتصادي</span>"),
    subtitle=t("Understand how macroeconomic conditions relate to food prices.", "حلّل ارتباط سعر الصرف والتضخم والفائدة بحركة أسعار السلع."),
    export_label=t("Export data", "تصدير البيانات"),
    export_data=export_df.to_csv(index=False).encode("utf-8"),
    export_filename=(
        f"foodwise_economic_impact_{st.session_state['ei_commodity'].lower().replace(' ', '_')}_"
        f"{st.session_state['ei_start'].strftime('%Y_%m')}_to_{st.session_state['ei_end'].strftime('%Y_%m')}.csv"
    ),
)

st.info(
    t(
        f"Connected to official CAPMAS & CBE historical data ({df['filter_id'].nunique()} commodities, "
        f"{earliest_date.strftime('%b %Y')} – {latest_date.strftime('%b %Y')}). "
        "All correlations and lag statistics are computed directly from the observed monthly series; "
        "exploratory correlations are descriptive and do not imply causation.",
        f"متصل ببيانات CAPMAS والبنك المركزي ({df['filter_id'].nunique()} سلعة، {fmt_month(earliest_date)} – {fmt_month(latest_date)}). "
        "معاملات الارتباط والتأخر الزمني محسوبة مباشرة من السلاسل الشهرية وهي وصفية ولا تعني علاقة سببية مباشرة.",
    ),
    icon=":material/info:",
)

with card("ei_filters"):
    f1, f2, f3, f4, f5 = st.columns([1.4, 1.2, 1.5, 1.05, 1.05], vertical_alignment="bottom")
    with f1:
        selected_commodity: str = st.selectbox(
            t("Commodity", "السلعة"),
            options=commodity_options,
            format_func=lambda x: item_label(x, item_ar_map),
            key="ei_commodity",
        )
    with f2:
        selected_category: str = st.selectbox(
            t("Category (optional)", "الفئة (اختياري)"),
            options=categories_list,
            format_func=lambda c: t("All categories", "كل الفئات") if c == "All categories" else cat_label(c),
            key="ei_category",
        )
    with f3:
        selected_ind_label: str = st.selectbox(
            t("Economic indicator", "المؤشر الاقتصادي"),
            options=indicator_options,
            format_func=lambda k: ECONOMIC_INDICATORS[k][2] if ar else k,
            key="ei_indicator",
        )
    with f4:
        start_date: pd.Timestamp = st.selectbox(
            t("Date range (from)", "من شهر"),
            options=all_dates,
            format_func=lambda d: fmt_month(d),
            key="ei_start",
            on_change=_sync_manual_dates,
        )
    with f5:
        end_date: pd.Timestamp = st.selectbox(
            t("Date range (to)", "إلى شهر"),
            options=all_dates,
            format_func=lambda d: fmt_month(d),
            key="ei_end",
            on_change=_sync_manual_dates,
        )

    sub_l, sub_r = st.columns([4.5, 1.0], vertical_alignment="center")
    with sub_l:
        st.caption(t("Monthly observations · Category narrows the commodity list; analysis uses one commodity.", "بيانات شهرية · اختيار الفئة يصفّي قائمة السلع؛ التحليل يتم لسلعة واحدة."))
    with sub_r:
        st.button(t("Reset filters", "إعادة الضبط"), key="reset_filters", on_click=_reset_filters, width="stretch")

ind_col, ind_unit, ind_ar_lbl, ind_ar_unit = ECONOMIC_INDICATORS[selected_ind_label]
ind_disp = ind_ar_lbl if ar else selected_ind_label
ind_unit_disp = ind_ar_unit if ar else ind_unit
comm_disp = item_label(selected_commodity, item_ar_map)

full_comm_df = df[df["filter_en"] == selected_commodity].sort_values("date").copy()
window_df = full_comm_df[(full_comm_df["date"] >= start_date) & (full_comm_df["date"] <= end_date)].copy()
n_obs = len(window_df)

lag_df = compute_lag_correlations(
    full_comm_df=full_comm_df,
    start_date=start_date,
    end_date=end_date,
    indicator_col=ind_col,
    max_lag=6,
)
lag_context = (selected_commodity, ind_col, pd.Timestamp(start_date), pd.Timestamp(end_date))
if "ei_lag" not in st.session_state or st.session_state.get("ei_lag_context") != lag_context:
    st.session_state["ei_lag"] = select_best_lag(lag_df, fallback=2)
    st.session_state["ei_lag_context"] = lag_context

section_header(
    t("Relationships at a glance", "نظرة سريعة على العلاقات"),
    t(f"{n_obs} monthly observations · CAPMAS & CBE data", f"{n_obs} قراءة شهرية · بيانات CAPMAS والبنك المركزي"),
)

if window_df.empty:
    st.warning(t("No observations found in the selected date range.", "لا توجد بيانات في الفترة المحددة."))
    st.stop()

latest_ind_val = float(window_df[ind_col].iloc[-1])
latest_obs_label = fmt_month(pd.Timestamp(window_df["date"].iloc[-1]), short=True)
sel_r, sel_n = safe_corr(window_df["price"], window_df[ind_col])

strongest_label = "N/A"
strongest_r: float | None = None
for col, lbl_en, lbl_ar in HEATMAP_FACTORS[1:]:
    r_cand, _ = safe_corr(window_df["price"], window_df[col])
    if r_cand is not None and (strongest_r is None or abs(r_cand) > abs(strongest_r)):
        strongest_r = r_cand
        strongest_label = lbl_ar if ar else lbl_en

current_lag = _coerce_lag(st.session_state.get("ei_lag"))
lag_row = lag_df[lag_df["Lag (months)"] == current_lag].iloc[0]
lag_r = lag_row["Pearson r"]
lag_n = int(lag_row["Matched months (n)"])

k1, k2, k3, k4 = st.columns(4, gap="medium")
kpi(k1, t("Selected Indicator", "المؤشر المختار"), f"{latest_ind_val:.2f} {ind_unit_disp}", f"{ind_disp} · {latest_obs_label}", INK)
kpi(
    k2,
    t("Correlation with Food Price", "الارتباط مع سعر السلعة"),
    f"{sel_r:+.2f}" if sel_r is not None else "N/A",
    f"{describe_correlation(sel_r)} · n = {sel_n}",
    LIME if (sel_r is not None and abs(sel_r) < 0.7) else ORANGE,
)
kpi(
    k3,
    t("Strongest Relationship", "أقوى علاقة مسجلة"),
    f"{strongest_r:+.2f}" if strongest_r is not None else "N/A",
    f"{strongest_label} · " + t("Largest |r| vs. price", "أكبر ارتباط مع السعر"),
    ORANGE,
)
kpi(
    k4,
    t("Selected Time Lag", "فترة التأخر الزمني"),
    t(f"{current_lag} months", f"{current_lag} شهر"),
    (f"r = {lag_r:+.2f} · n = {lag_n}" if pd.notna(lag_r) else t(f"Insufficient pairs · n = {lag_n}", f"بيانات غير كافية · n = {lag_n}")),
    INK_2,
)

horizon_labels = {"Full history": t("Full history", "كامل التاريخ"), "5 years": t("5 years", "5 سنوات"), "1 year": t("1 year", "سنة واحدة")}
with card("ei_dual"):
    ch_l, ch_r = st.columns([3.2, 1.6], vertical_alignment="center")
    with ch_l:
        card_header(
            t("Food prices & economic conditions", "أسعار الغذاء والمؤشرات الاقتصادية"),
            t(f"{comm_disp} vs. {ind_disp} · Monthly levels", f"{comm_disp} مقابل {ind_disp} · مستويات شهرية"),
        )
    with ch_r:
        st.segmented_control(
            t("Time window", "النطاق الزمني"),
            options=["Full history", "5 years", "1 year"],
            format_func=lambda opt: horizon_labels.get(opt, opt),
            selection_mode="single",
            key="ei_horizon",
            on_change=_apply_horizon,
            label_visibility="collapsed",
            width="stretch",
        )

    st.plotly_chart(
        render_dual_axis_chart(window_df, comm_disp, ind_disp, ind_col, ind_unit_disp),
        width="stretch",
        config={"displayModeBar": False},
    )
    st.caption(
        t(
            "Separate axis scales show co-movement, not equal magnitudes. Shared trends in levels can produce misleading correlations.",
            "المحوران المنفصلان يوضحان التحرك المشترك وليس تساوي القيم؛ تشابه الاتجاه العام قد يرفع الارتباط ظاهرياً.",
        )
    )

left_col, right_col = st.columns([1.1, 1.0], gap="medium")

with left_col:
    with card("ei_heatmap"):
        card_header(
            t("Correlation heatmap", "خريطة الارتباط"),
            t(f"{comm_disp} & five key macro indicators", f"{comm_disp} و5 مؤشرات اقتصادية رئيسية"),
            badge=t("PEARSON r", "معامل بيرسون"),
            badge_variant="lime",
        )
        hm_fig, corr_table = render_correlation_heatmap(window_df)
        st.plotly_chart(hm_fig, width="stretch", config={"displayModeBar": False})
        with st.expander(t("View correlation values as a table", "عرض قيم الارتباط في جدول")):
            st.dataframe(corr_table.round(3), width="stretch")
        st.caption(t("Colors show direction, not benefit or harm. N/A means fewer than 3 valid pairs or zero variation.", "الألوان توضح اتجاه العلاقة فقط؛ N/A تعني بيانات غير كافية."))

with right_col:
    with card("ei_lag"):
        card_header(
            t("Lag analysis", "تحليل التأخر الزمني (Lag)"),
            t("Indicator at t − lag vs. food price monthly change at t", "المؤشر قبل k أشهر مقابل التغير الشهري لسعر السلعة"),
            badge=t("EXPLORATORY", "استكشافي"),
            badge_variant="neutral",
        )
        lag_c1, lag_c2 = st.columns([1.2, 1.8], vertical_alignment="center")
        with lag_c1:
            selected_lag = st.selectbox(
                t("Selected lag", "فترة التأخر"),
                options=list(range(7)),
                format_func=lambda m: t(f"{m} month" if m == 1 else f"{m} months", f"{m} شهر"),
                key="ei_lag",
            )
        with lag_c2:
            st.caption(f"**{ind_disp}**")
            st.caption(t("Positive lag places the indicator earlier than the food price change.", "التأخر الموجب يقيس أثر المؤشر قبل تغير سعر الغذاء."))

        st.plotly_chart(render_lag_chart(lag_df, selected_lag=selected_lag), width="stretch", config={"displayModeBar": False})

        sel_lag_row = lag_df[lag_df["Lag (months)"] == selected_lag].iloc[0]
        sel_lag_r = sel_lag_row["Pearson r"]
        sel_lag_n = int(sel_lag_row["Matched months (n)"])
        if pd.notna(sel_lag_r):
            st.info(
                t(
                    f"At a {selected_lag}-month lag: **r = {sel_lag_r:+.2f}** across {sel_lag_n} matched months.",
                    f"عند تأخر {selected_lag} شهر: **r = {sel_lag_r:+.2f}** عبر {sel_lag_n} شهراً.",
                ),
                icon=":material/analytics:",
            )
        else:
            st.info(t(f"At a {selected_lag}-month lag: insufficient valid pairs ({sel_lag_n} months).", "بيانات غير كافية لهذا التأخر الزمني."), icon=":material/analytics:")

        with st.expander(t("View lag values & sample counts", "عرض جدول قيم التأخر الزمني")):
            lag_disp = lag_df.copy()
            if ar:
                lag_disp = lag_disp.rename(columns={"Lag (months)": "التأخر (أشهر)", "Pearson r": "معامل بيرسون r", "Matched months (n)": "عدد الأشهر"})
            r_col = "معامل بيرسون r" if ar else "Pearson r"
            st.dataframe(lag_disp, hide_index=True, width="stretch", column_config={r_col: st.column_config.NumberColumn(r_col, format="%+.3f")})

st.warning(
    t(
        "**Relationships are not proof of causation.** These exploratory correlations do not isolate policy, "
        "exchange-rate, or inflation effects. Shared trends, seasonality, omitted variables, and the chosen "
        "period can all change the result. No causal model or significance test is connected.",
        "**الارتباط لا يعني السببية.** هذه الارتباطات الاستكشافية لا تعزل أثر السياسة النقدية أو الصرف أو التضخم بشكل سببي، وقد تتأثر بالموسمية والاتجاه العام وطول الفترة المختارة.",
    ),
    icon=":material/warning:",
)

with st.expander(t("Methodology & Data Notes", "منهجية التحليل وملاحظات البيانات")):
    if ar:
        st.markdown(
            f"""
            - **مصادر البيانات:** أسعار الغذاء الشهرية من CAPMAS متكاملة مع مؤشرات البنك المركزي المصري — أسعار صرف الدولار، معدلات التضخم الشهرية (العام والأساسي والسلع المحددة إدارياً والخضر والفاكهة)، وأسعار الفائدة الأساسية — خلال الفترة **{fmt_month(earliest_date)} – {fmt_month(latest_date)}**.
            - **ارتباطات نفس الشهر:** تُحسب بمعامل بيرسون `r` على مستويات القيم داخل النافذة الزمنية المحددة.
            - **تحليل التأخر الزمني (0–6 أشهر):** إزاحة المؤشر الاقتصادي للوراء `k` شهر عبر كامل التاريخ قبل ربطه بنسبة التغير الشهري في سعر الغذاء.
            - **القيود:** التحليل استكشافي غير معدّل للاتجاه العام أو الموسمية، ولا يمثل نموذج سببية قياسياً.
            """
        )
    else:
        st.markdown(
            f"""
            - **Data Sources:** Official monthly CAPMAS food prices harmonized with Central Bank of Egypt (CBE) macroeconomic indicators — USD/EGP exchange rates (buy/sell mean, month-end close, volatility, and monthly % change), monthly inflation rates (headline, core, regulated items, and fruits & vegetables), and CBE overnight deposit & lending rates — from **{earliest_date.strftime('%B %Y')} – {latest_date.strftime('%B %Y')}**.
            - **Same-Month Level Correlations:** Measured using Pearson correlation (`r`) on same-month levels within the selected date window.
            - **Lag Analysis (0–6 Months):** Shifts the selected macroeconomic indicator earlier by `k` months across the commodity's full history before slicing to the selected window, then correlates the lagged indicator with the commodity's monthly price change (%) at month `t`.
            - **Limitations:** Correlations are exploratory and unadjusted for shared trends or seasonality; no econometric causality model or statistical significance filter is implied.
            """
        )

footer(t("FoodWise Egypt • Food Price Intelligence Platform", "فود وايز مصر • منصة ذكاء أسعار الغذاء"))
