"""Weather Impact page for the FoodWise Egypt Streamlit dashboard."""
from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from i18n import REGION_LABELS_AR, build_item_ar_map, fmt_month, is_ar, item_label, t
from sidebar import render_sidebar
from theme import (
    INK,
    INK_2,
    LIME,
    LIME_DARK,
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
from utils import load_master_data, load_weather_regions

st.set_page_config(
    page_title=t("Weather Impact | FoodWise Egypt", "تأثير الطقس | فود وايز مصر"),
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)
render_sidebar()
apply_theme()
ar = is_ar()

REGION_LABELS = {
    "Greater_Cairo": ("Greater Cairo", REGION_LABELS_AR["Greater_Cairo"]),
    "West_Delta_Beheira": ("Beheira (West Delta)", REGION_LABELS_AR["West_Delta_Beheira"]),
    "East_Delta_Sharqia": ("Sharqia (East Delta)", REGION_LABELS_AR["East_Delta_Sharqia"]),
    "Upper_Egypt_Minya": ("Minya (Upper Egypt)", REGION_LABELS_AR["Upper_Egypt_Minya"]),
}

COMPARE_METRICS = {
    "Mean temperature (°C)": ("temp_mean", "mean", "°C", "متوسط الحرارة (°C)"),
    "Total precipitation (mm)": ("precip_sum", "sum", "mm", "إجمالي الأمطار (مم)"),
    "Heatwave days (days)": ("heatwave_days", "sum", "days", "أيام الموجات الحارة"),
    "Cold days (days)": ("cold_days", "sum", "days", "أيام البرودة الشديدة"),
    "Mean relative humidity (%)": ("humidity_mean", "mean", "%", "متوسط الرطوبة النسبية (%)"),
    "Peak max temperature (°C)": ("temp_max", "max", "°C", "أعلى حرارة عظمى (°C)"),
}

WEATHER_VARS = {
    "Mean temperature (°C)": ("temp_mean", "°C", "متوسط الحرارة (°C)"),
    "Max temperature (°C)": ("temp_max", "°C", "أقصى حرارة (°C)"),
    "Min temperature (°C)": ("temp_min", "°C", "أدنى حرارة (°C)"),
    "Total precipitation (mm)": ("precip_sum", "mm", "إجمالي الأمطار (مم)"),
    "Relative humidity (%)": ("humidity_mean", "%", "الرطوبة النسبية (%)"),
    "Heatwave days": ("heatwave_days", "days", "أيام الموجات الحارة"),
    "Cold days": ("cold_days", "days", "أيام البرودة الشديدة"),
}

PRICE_MEASURES = {
    "Price change (% MoM)": ("price_mom_pct", "% MoM", "التغير الشهري للسعر (%)"),
    "Price level (EGP)": ("price", "EGP", "مستوى السعر (جنيه)"),
}


def reg_disp(reg_key: str) -> str:
    pair = REGION_LABELS.get(reg_key)
    if not pair:
        return reg_key
    return pair[1] if is_ar() else pair[0]


@st.cache_data(show_spinner=False)
def prepare_weather_data(raw_weather: pd.DataFrame) -> pd.DataFrame:
    """Add timestamp date column to regional weather data."""
    w = raw_weather.copy()
    w["date"] = pd.to_datetime(dict(year=w["year"], month=w["month"], day=1))
    return w.sort_values(["region", "date"])


@st.cache_data(show_spinner=False)
def prepare_price_data(raw_master: pd.DataFrame) -> pd.DataFrame:
    """Compute per-commodity MoM % change on national CAPMAS master prices."""
    df = raw_master.sort_values(["filter_id", "date"]).copy()
    df["price_mom_pct"] = df.groupby("filter_id")["price"].pct_change() * 100.0
    return df


def render_regional_comparison_chart(
    weather_window: pd.DataFrame,
    selected_region: str,
    compare_label: str,
) -> tuple[go.Figure, pd.DataFrame]:
    """Build a horizontal bar chart comparing all 4 regions over the selected period."""
    col, _, unit, ar_lbl = COMPARE_METRICS[compare_label]
    disp_metric = ar_lbl if is_ar() else compare_label
    grouped = (
        weather_window.groupby("region", as_index=False)
        .agg(
            temp_mean=("temp_mean", "mean"),
            precip_sum=("precip_sum", "sum"),
            heatwave_days=("heatwave_days", "sum"),
            cold_days=("cold_days", "sum"),
            humidity_mean=("humidity_mean", "mean"),
            temp_max=("temp_max", "max"),
        )
    )
    grouped["region_label"] = grouped["region"].map(reg_disp)
    order_keys = list(REGION_LABELS.keys())
    grouped["order_idx"] = grouped["region"].apply(lambda r: order_keys.index(r) if r in order_keys else 99)
    grouped = grouped.sort_values("order_idx", ascending=False)

    vals = grouped[col].astype(float)
    colors = [ORANGE if r == selected_region else "#D4D4D8" for r in grouped["region"]]
    text_fmt = ".0f" if unit == "days" else ".1f"

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=grouped["region_label"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:{text_fmt}} {unit}" for v in vals],
            textposition="outside",
            hovertemplate=f"<b>%{{y}}</b><br>{disp_metric}: <b>%{{x:{text_fmt}}} {unit}</b><extra></extra>",
        )
    )
    max_x = max(float(vals.max()), 1.0)
    fig.update_layout(
        margin=dict(l=8, r=42, t=12, b=12),
        showlegend=False,
        xaxis=dict(title=disp_metric, range=[0, max_x * 1.25], zeroline=True),
        yaxis=dict(title=None, showgrid=False),
    )
    style_chart(fig, height=265)

    table_df = (
        grouped.sort_values("order_idx")[
            ["region_label", "temp_mean", "precip_sum", "heatwave_days", "cold_days", "humidity_mean"]
        ]
        .rename(
            columns={
                "region_label": t("Region", "المنطقة"),
                "temp_mean": t("Mean Temp (°C)", "متوسط الحرارة (°C)"),
                "precip_sum": t("Total Precip (mm)", "إجمالي الأمطار (مم)"),
                "heatwave_days": t("Heatwave Days", "أيام الموجات الحارة"),
                "cold_days": t("Cold Days", "أيام البرودة"),
                "humidity_mean": t("Mean Humidity (%)", "متوسط الرطوبة (%)"),
            }
        )
    )
    return fig, table_df


def render_weather_time_chart(reg_weather: pd.DataFrame) -> go.Figure:
    """Render a dual-axis combo chart: temperature line + precipitation bars over time."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=reg_weather["date"],
            y=reg_weather["precip_sum"],
            name=t("Precipitation (mm · Right axis)", "الأمطار (مم · المحور الأيمن)"),
            marker_color="rgba(20, 20, 20, 0.22)",
            hovertemplate=f"<b>%{{x|%b %Y}}</b><br>{t('Precipitation', 'الأمطار')}: <b>%{{y:.1f}} mm</b><extra></extra>",
        ),
        secondary_y=True,
    )

    fig.add_trace(
        go.Scatter(
            x=reg_weather["date"],
            y=reg_weather["temp_mean"],
            name=t("Mean temperature (°C · Left axis)", "متوسط الحرارة (°C · المحور الأيسر)"),
            mode="lines+markers",
            line=dict(color=ORANGE, width=2.6, shape="spline", smoothing=0.35),
            marker=dict(size=6, color=ORANGE, line=dict(color="#fff", width=1.5)),
            hovertemplate=f"<b>%{{x|%b %Y}}</b><br>{t('Mean temp', 'متوسط الحرارة')}: <b>%{{y:.2f}} °C</b><extra></extra>",
        ),
        secondary_y=False,
    )

    fig.update_layout(
        margin=dict(l=12, r=12, t=28, b=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title=None, showgrid=False, tickformat="%b %Y"),
    )
    style_chart(fig, height=300)
    fig.update_yaxes(title_text=t("Temperature (°C)", "درجة الحرارة (°C)"), secondary_y=False)
    fig.update_yaxes(title_text=t("Precipitation (mm)", "الأمطار (مم)"), secondary_y=True, showgrid=False)
    return fig


def render_weather_scatter(
    merged_df: pd.DataFrame,
    weather_label: str,
    price_label: str,
) -> tuple[go.Figure, float | None, int]:
    """Render a scatter plot of monthly weather values vs. national food price measure."""
    w_col, w_unit, w_ar = WEATHER_VARS[weather_label]
    p_col, p_unit, p_ar = PRICE_MEASURES[price_label]
    w_disp = w_ar if is_ar() else weather_label
    p_disp = p_ar if is_ar() else price_label

    valid = merged_df.dropna(subset=[w_col, p_col]).copy()
    valid["month_str"] = valid["date"].dt.strftime("%b %Y")

    r_val: float | None = None
    if len(valid) >= 3 and valid[w_col].nunique() > 1 and valid[p_col].nunique() > 1:
        r_calc = float(valid[w_col].corr(valid[p_col]))
        if pd.notna(r_calc):
            r_val = r_calc

    fig = go.Figure(
        go.Scatter(
            x=valid[w_col],
            y=valid[p_col],
            mode="markers",
            marker=dict(size=9, color=ORANGE, opacity=0.82, line=dict(color=INK, width=1)),
            customdata=valid["month_str"],
            hovertemplate=(
                "<b>%{customdata}</b><br>"
                f"{w_disp}: <b>%{{x:.2f}} {w_unit}</b><br>"
                f"{p_disp}: <b>%{{y:.2f}} {p_unit}</b><extra></extra>"
            ),
        )
    )
    fig.update_layout(
        margin=dict(l=12, r=12, t=16, b=12),
        showlegend=False,
        xaxis=dict(title=w_disp),
        yaxis=dict(title=p_disp),
    )
    return style_chart(fig, height=295), r_val, len(valid)


# ---------------------------------------------------------------------------
# Page Execution
# ---------------------------------------------------------------------------
raw_master = load_master_data()
raw_weather = load_weather_regions()

if raw_master.empty or raw_weather.empty:
    hero(
        t("🌦️ CLIMATE & REGIONAL SIGNALS", "🌦️ المؤشرات المناخية والإقليمية"),
        t("Weather <span>Impact</span>", "تأثير <span>الطقس</span>"),
        t("Explore regional weather patterns and their relationship with food prices.", "استكشف أنماط الطقس في 4 مناطق مصرية وعلاقتها بالأسعار."),
    )
    st.warning(t("Required market and regional climate datasets are currently unavailable.", "بيانات السوق والمناخ الإقليمي غير متاحة حالياً."))
    st.stop()

item_ar_map = build_item_ar_map(raw_master)
weather_df = prepare_weather_data(raw_weather)
price_df = prepare_price_data(raw_master)

all_dates = [pd.Timestamp(d) for d in sorted(weather_df["date"].unique())]
earliest_date = all_dates[0]
latest_date = all_dates[-1]
default_1y_start = next((d for d in all_dates if d >= latest_date - pd.DateOffset(months=11)), earliest_date)

region_keys = list(REGION_LABELS.keys())
all_commodities = sorted(price_df["filter_en"].unique().tolist())
default_commodity = "Unpacked Wheat Flour 72%" if "Unpacked Wheat Flour 72%" in all_commodities else all_commodities[0]

if "wi_region" not in st.session_state or st.session_state["wi_region"] not in region_keys:
    st.session_state["wi_region"] = "Greater_Cairo"
if "wi_commodity" not in st.session_state or st.session_state["wi_commodity"] not in all_commodities:
    st.session_state["wi_commodity"] = default_commodity
if "wi_start" not in st.session_state or st.session_state["wi_start"] not in all_dates:
    st.session_state["wi_start"] = default_1y_start
if "wi_end" not in st.session_state or st.session_state["wi_end"] not in all_dates:
    st.session_state["wi_end"] = latest_date
if "wi_horizon" not in st.session_state:
    st.session_state["wi_horizon"] = "1 year"
if "wi_compare_by" not in st.session_state:
    st.session_state["wi_compare_by"] = "Mean temperature (°C)"
if "wi_scatter_weather" not in st.session_state:
    st.session_state["wi_scatter_weather"] = "Mean temperature (°C)"
if "wi_scatter_price" not in st.session_state:
    st.session_state["wi_scatter_price"] = "Price change (% MoM)"


def _reset_filters() -> None:
    st.session_state["wi_region"] = "Greater_Cairo"
    st.session_state["wi_commodity"] = default_commodity
    st.session_state["wi_start"] = default_1y_start
    st.session_state["wi_end"] = latest_date
    st.session_state["wi_horizon"] = "1 year"


def _apply_horizon() -> None:
    horizon = st.session_state.get("wi_horizon")
    end_dt = st.session_state.get("wi_end", latest_date)
    if horizon == "All":
        st.session_state["wi_start"] = earliest_date
        st.session_state["wi_end"] = latest_date
    elif horizon == "5 years":
        target_start = end_dt - pd.DateOffset(months=59)
        st.session_state["wi_start"] = next((d for d in all_dates if d >= target_start), earliest_date)
    elif horizon == "1 year":
        target_start = end_dt - pd.DateOffset(months=11)
        st.session_state["wi_start"] = next((d for d in all_dates if d >= target_start), earliest_date)


def _sync_manual_dates() -> None:
    if st.session_state["wi_start"] > st.session_state["wi_end"]:
        st.session_state["wi_end"] = st.session_state["wi_start"]
    st.session_state["wi_horizon"] = None


exp_weather = weather_df[
    (weather_df["region"] == st.session_state["wi_region"])
    & (weather_df["date"] >= st.session_state["wi_start"])
    & (weather_df["date"] <= st.session_state["wi_end"])
]
exp_price = price_df[price_df["filter_en"] == st.session_state["wi_commodity"]][
    ["year", "month", "filter_id", "filter_en", "category_en", "price", "price_mom_pct"]
]
exp_merged = pd.merge(exp_weather, exp_price, on=["year", "month"], how="left").sort_values("date")

page_header(
    badge=t("🌦️ CLIMATE & REGIONAL SIGNALS", "🌦️ المؤشرات المناخية والإقليمية"),
    title=t("Weather <span>Impact</span>", "تأثير <span>الطقس</span>"),
    subtitle=t("Explore regional weather patterns and their relationship with food prices.", "استكشف أنماط الطقس في 4 مناطق مصرية وعلاقتها بالأسعار."),
    export_label=t("Export data", "تصدير البيانات"),
    export_data=exp_merged.to_csv(index=False).encode("utf-8"),
    export_filename=(
        f"foodwise_weather_impact_{st.session_state['wi_region'].lower()}_"
        f"{st.session_state['wi_start'].strftime('%Y_%m')}_to_{st.session_state['wi_end'].strftime('%Y_%m')}.csv"
    ),
)

st.info(
    t(
        f"Connected to regional Open-Meteo climate records (4 strategic Egyptian regions, "
        f"{earliest_date.strftime('%b %Y')} – {latest_date.strftime('%b %Y')}) aligned by month "
        "with national CAPMAS commodity prices.",
        f"متصل بسجلات المناخ الإقليمية (4 مناطق استراتيجية في مصر، {fmt_month(earliest_date)} – {fmt_month(latest_date)}) متوافقة شهرياً مع أسعار السلع القومية من CAPMAS.",
    ),
    icon=":material/info:",
)

with card("wi_filters"):
    f1, f2, f3, f4, f5 = st.columns([1.4, 1.5, 1.1, 1.1, 0.85], vertical_alignment="bottom")
    with f1:
        selected_region: str = st.selectbox(
            t("Region", "المنطقة"),
            options=region_keys,
            format_func=reg_disp,
            key="wi_region",
        )
    with f2:
        selected_commodity: str = st.selectbox(
            t("Commodity", "السلعة"),
            options=all_commodities,
            format_func=lambda x: item_label(x, item_ar_map),
            key="wi_commodity",
        )
    with f3:
        start_date: pd.Timestamp = st.selectbox(
            t("Date range (from)", "من شهر"),
            options=all_dates,
            format_func=lambda d: fmt_month(d),
            key="wi_start",
            on_change=_sync_manual_dates,
        )
    with f4:
        end_date: pd.Timestamp = st.selectbox(
            t("Date range (to)", "إلى شهر"),
            options=all_dates,
            format_func=lambda d: fmt_month(d),
            key="wi_end",
            on_change=_sync_manual_dates,
        )
    with f5:
        st.button(t("Reset filters", "إعادة الضبط"), key="reset_filters", on_click=_reset_filters, width="stretch")

    c_l, c_r = st.columns([4.2, 1.0])
    with c_l:
        st.caption(t("Region filters weather only. The selected commodity uses the same national CAPMAS price series in every region.", "فلتر المنطقة يغيّر بيانات الطقس فقط، بينما سلسلة أسعار السلعة موحدة على مستوى الجمهورية."))
    with c_r:
        st.caption(t("Aligned by month", "ربط شهري"))

selected_region_label = reg_disp(selected_region)
selected_comm_disp = item_label(selected_commodity, item_ar_map)

weather_window = weather_df[(weather_df["date"] >= start_date) & (weather_df["date"] <= end_date)].copy()
reg_weather = weather_window[weather_window["region"] == selected_region].sort_values("date")
comm_price = price_df[price_df["filter_en"] == selected_commodity][
    ["year", "month", "filter_id", "filter_en", "category_en", "price", "price_mom_pct"]
]
merged_df = pd.merge(reg_weather, comm_price, on=["year", "month"], how="inner").sort_values("date")
n_months = len(reg_weather)

section_header(
    t(f"{selected_region_label} at a glance", f"مؤشرات طقس {selected_region_label}"),
    t(f"{n_months} selected months · Open-Meteo & CAPMAS data", f"{n_months} شهراً مختاراً · بيانات Open-Meteo وCAPMAS"),
)

if reg_weather.empty:
    st.warning(t("No weather observations found for the selected date range.", "لا توجد بيانات طقس في الفترة المحددة."))
    st.stop()

avg_temp = float(reg_weather["temp_mean"].mean())
total_precip = float(reg_weather["precip_sum"].sum())
total_heatwave = int(reg_weather["heatwave_days"].sum())

valid_price = merged_df.dropna(subset=["price"])
if not valid_price.empty and pd.notna(valid_price["price_mom_pct"].iloc[-1]):
    latest_mom = float(valid_price["price_mom_pct"].iloc[-1])
    latest_mom_str = f"{latest_mom:+.1f}%"
    latest_p_date = fmt_month(pd.Timestamp(valid_price["date"].iloc[-1]), short=True)
    mom_delta = f"{latest_p_date} · " + t("MoM · National series (not regional)", "شهرياً · سعر قومي")
    mom_dot = ORANGE if latest_mom > 0.05 else (LIME if latest_mom < -0.05 else INK_2)
else:
    latest_mom_str = "N/A"
    mom_delta = t("No prior month in range", "لا يوجد شهر سابق")
    mom_dot = INK_2

k1, k2, k3, k4 = st.columns(4, gap="medium")
kpi(k1, t("Average Temperature", "متوسط درجة الحرارة"), f"{avg_temp:.1f} °C", t("Selected-period mean · Regional temperature", "متوسط الفترة المختارة · إقليمي"), ORANGE)
kpi(k2, t("Total Precipitation", "إجمالي الأمطار"), f"{total_precip:.1f} " + t("mm", "مم"), t("Selected-period total · Regional rainfall", "إجمالي الفترة المختارة · إقليمي"), INK)
kpi(k3, t("Heatwave Days", "أيام الموجات الحارة"), t(f"{total_heatwave} days", f"{total_heatwave} يوم"), t("Selected-period total · Days ≥ 35°C", "أيام بحرارة ≥ 35°C"), ORANGE if total_heatwave > 0 else LIME)
kpi(k4, t("Selected Commodity Price Change", "تغير سعر السلعة المختارة"), latest_mom_str, mom_delta, mom_dot)

mid_l, mid_r = st.columns([1.0, 1.35], gap="medium")
horizon_labels = {"1 year": t("1 year", "سنة واحدة"), "5 years": t("5 years", "5 سنوات"), "All": t("All", "الكل")}

with mid_l:
    with card("wi_reg_comp"):
        card_header(
            t("Regional weather comparison", "مقارنة الطقس بين المناطق"),
            t("Same period across all four regions", "نفس الفترة عبر المناطق الأربع"),
            badge=t("FOUR REGIONS", "4 مناطق"),
            badge_variant="ink",
        )
        compare_by = st.selectbox(
            t("Compare by", "المقارنة حسب"),
            options=list(COMPARE_METRICS.keys()),
            format_func=lambda k: COMPARE_METRICS[k][3] if ar else k,
            key="wi_compare_by",
        )
        st.caption(t(f"Highlighted region: **{selected_region_label}**", f"المنطقة المحددة: **{selected_region_label}**"))

        comp_fig, comp_table = render_regional_comparison_chart(weather_window, selected_region, compare_by)
        st.plotly_chart(comp_fig, width="stretch", config={"displayModeBar": False})

        with st.expander(t("View four-region comparison values", "عرض جدول مقارنة المناطق الأربع")):
            t_col = t("Mean Temp (°C)", "متوسط الحرارة (°C)")
            p_col = t("Total Precip (mm)", "إجمالي الأمطار (مم)")
            h_col = t("Mean Humidity (%)", "متوسط الرطوبة (%)")
            st.dataframe(
                comp_table,
                hide_index=True,
                width="stretch",
                column_config={
                    t_col: st.column_config.NumberColumn(t_col, format="%.2f"),
                    p_col: st.column_config.NumberColumn(p_col, format="%.1f"),
                    h_col: st.column_config.NumberColumn(h_col, format="%.1f"),
                },
            )
        st.caption(t("Summary of monthly climate metrics over the selected period.", "ملخص المؤشرات المناخية الشهرية خلال الفترة المختارة."))

with mid_r:
    with card("wi_time"):
        wt_l, wt_r = st.columns([2.6, 1.8], vertical_alignment="center")
        with wt_l:
            card_header(
                t("Weather over time", "تطور الطقس عبر الزمن"),
                t(f"{selected_region_label} · Temperature & precipitation", f"{selected_region_label} · الحرارة والأمطار"),
            )
        with wt_r:
            st.segmented_control(
                t("Time window", "النطاق الزمني"),
                options=["1 year", "5 years", "All"],
                format_func=lambda opt: horizon_labels.get(opt, opt),
                selection_mode="single",
                key="wi_horizon",
                on_change=_apply_horizon,
                label_visibility="collapsed",
                width="stretch",
            )
        st.plotly_chart(render_weather_time_chart(reg_weather), width="stretch", config={"displayModeBar": False})
        st.caption(t("Regional source: Open-Meteo historical & daily climate records. Temperature and precipitation use separate axes.", "المصدر الإقليمي: سجلات Open-Meteo المناخية. الحرارة والأمطار على محورين منفصلين."))

bot_l, bot_r = st.columns([1.3, 1.0], gap="medium")

with bot_l:
    with card("wi_scatter"):
        card_header(
            t("Weather & food price relationship", "العلاقة بين الطقس وسعر الغذاء"),
            t(f"{selected_region_label} weather · {selected_comm_disp}", f"طقس {selected_region_label} · {selected_comm_disp}"),
            badge=t("SCATTER VIEW", "مخطط الانتشار"),
            badge_variant="neutral",
        )
        sc1, sc2 = st.columns(2)
        with sc1:
            scatter_weather = st.selectbox(
                t("Weather variable", "متغير الطقس"),
                options=list(WEATHER_VARS.keys()),
                format_func=lambda k: WEATHER_VARS[k][2] if ar else k,
                key="wi_scatter_weather",
            )
        with sc2:
            scatter_price = st.selectbox(
                t("Food price measure", "مقياس السعر"),
                options=list(PRICE_MEASURES.keys()),
                format_func=lambda k: PRICE_MEASURES[k][2] if ar else k,
                key="wi_scatter_price",
            )

        sc_fig, sc_r, sc_n = render_weather_scatter(merged_df, scatter_weather, scatter_price)
        r_note = f"r = {sc_r:+.2f}" if sc_r is not None else "r = N/A"
        st.caption(t(f"{sc_n} monthly pairs · {r_note} · Exploratory only", f"{sc_n} شهر متطابق · {r_note} · للعرض الاستكشافي فقط"))

        if sc_n == 0:
            st.info(t("No matched monthly pairs available for the selected filters.", "لا توجد أزواج شهرية متطابقة للفلاتر المحددة."))
        else:
            st.plotly_chart(sc_fig, width="stretch", config={"displayModeBar": False})
        st.caption(t("Co-occurrence is not causation; the price is a national CAPMAS series.", "التزامن لا يعني السببية؛ السعر يعبر عن المتوسط القومي على مستوى الجمهورية."))

with bot_r:
    with card("wi_obs"):
        card_header(
            t("Weather-related observations", "ملاحظات مناخية مستخلصة"),
            t("Descriptive insights computed from selected data", "ملخص وصفي محسوب من الفترة المختارة"),
            badge=t("DATA SUMMARY", "ملخص البيانات"),
            badge_variant="lime",
        )

        reg_col_tbl = t("Region", "المنطقة")
        t_col_tbl = t("Mean Temp (°C)", "متوسط الحرارة (°C)")
        p_col_tbl = t("Total Precip (mm)", "إجمالي الأمطار (مم)")
        hottest = comp_table.sort_values(t_col_tbl, ascending=False).iloc[0]
        coolest = comp_table.sort_values(t_col_tbl, ascending=True).iloc[0]
        wettest = comp_table.sort_values(p_col_tbl, ascending=False).iloc[0]
        driest = comp_table.sort_values(p_col_tbl, ascending=True).iloc[0]

        insight_card(
            meta=t("01 · Temperature gradient", "01 · التدرج الحراري"),
            title=t("Regional temperature differences", "الفروق الحرارية بين المناطق"),
            body=t(
                f"In this period, {hottest[reg_col_tbl]} has the highest mean temperature at {hottest[t_col_tbl]:.1f} °C, compared with {coolest[reg_col_tbl]} at {coolest[t_col_tbl]:.1f} °C.",
                f"خلال هذه الفترة سجلت {hottest[reg_col_tbl]} أعلى متوسط حرارة ({hottest[t_col_tbl]:.1f} °C) مقابل {coolest[reg_col_tbl]} ({coolest[t_col_tbl]:.1f} °C).",
            ),
            accent=ORANGE,
        )

        insight_card(
            meta=t("02 · Precipitation spread", "02 · توزيع الأمطار"),
            title=t("Rainfall varies across regions", "تفاوت هطول الأمطار إقليمياً"),
            body=t(
                f"Cumulative precipitation ranges from {driest[p_col_tbl]:.1f} mm ({driest[reg_col_tbl]}) to {wettest[p_col_tbl]:.1f} mm ({wettest[reg_col_tbl]}). Rainfall differences alone do not establish a price effect.",
                f"تراوح إجمالي الأمطار بين {driest[p_col_tbl]:.1f} مم في {driest[reg_col_tbl]} و{wettest[p_col_tbl]:.1f} مم في {wettest[reg_col_tbl]}.",
            ),
            accent=INK,
        )

        r_phrase = f"r = {sc_r:+.2f}" if sc_r is not None else t("insufficient valid pairs", "بيانات غير كافية")
        w_disp_obs = WEATHER_VARS[scatter_weather][2] if ar else scatter_weather.lower()
        p_disp_obs = PRICE_MEASURES[scatter_price][2] if ar else scatter_price.lower()
        insight_card(
            meta=t("03 · Analytical context", "03 · السياق التحليلي"),
            title=t("Keep the wider context in view", "قراءة التأثير ضمن الصورة الكاملة"),
            body=t(
                f"Across {sc_n} matched months, {selected_comm_disp} ({p_disp_obs}) shows {r_phrase} with {selected_region_label} {w_disp_obs}. Weather co-occurs with seasonality and exchange-rate cycles.",
                f"عبر {sc_n} شهراً، بلغ ارتباط {selected_comm_disp} ({p_disp_obs}) مع {w_disp_obs} في {selected_region_label}: {r_phrase}. يتزامن الطقس مع دورات المواسم وسعر الصرف.",
            ),
            accent=LIME_DARK,
        )
        st.caption(t(f"{len(merged_df)} monthly matches for the selected region and commodity.", f"{len(merged_df)} شهر متطابق للمنطقة والسلعة المختارة."))

with st.expander(t("View matched regional weather & master price data", "عرض جدول بيانات الطقس والأسعار المتطابقة")):
    disp = merged_df[
        ["year", "month", "region", "temp_mean", "temp_max", "temp_min", "precip_sum", "humidity_mean", "heatwave_days", "cold_days", "filter_en", "price", "price_mom_pct"]
    ].copy()
    disp["region"] = disp["region"].map(reg_disp)
    if ar:
        disp["filter_en"] = disp["filter_en"].map(lambda x: item_label(x, item_ar_map))
    disp = disp.rename(
        columns={
            "year": t("Year", "السنة"),
            "month": t("Month", "الشهر"),
            "region": t("Region", "المنطقة"),
            "temp_mean": t("Mean Temp (°C)", "متوسط الحرارة (°C)"),
            "temp_max": t("Max Temp (°C)", "العظمى (°C)"),
            "temp_min": t("Min Temp (°C)", "الصغرى (°C)"),
            "precip_sum": t("Precip (mm)", "الأمطار (مم)"),
            "humidity_mean": t("Humidity (%)", "الرطوبة (%)"),
            "heatwave_days": t("Heatwave Days", "أيام حارة"),
            "cold_days": t("Cold Days", "أيام باردة"),
            "filter_en": t("Commodity", "السلعة"),
            "price": t("Price (EGP)", "السعر (جنيه)"),
            "price_mom_pct": t("MoM Change (%)", "التغير (%)"),
        }
    )
    st.dataframe(disp, hide_index=True, width="stretch")

with st.expander(t("Methodology & Regional Data Notes", "منهجية البيانات الإقليمية والقيود")):
    if ar:
        st.markdown(
            f"""
            - **التغطية المناخية الإقليمية:** مؤشرات مناخية شهرية (متوسط وأقصى وأدنى حرارة، إجمالي الأمطار، متوسط الرطوبة، أيام الموجات الحارة ≥ 35°C، وأيام البرودة ≤ 7°C) لأربع مناطق استراتيجية — **القاهرة الكبرى**، **غرب الدلتا (البحيرة)**، **شرق الدلتا (الشرقية)**، و**صعيد مصر (المنيا)** (**{fmt_month(earliest_date)} – {fmt_month(latest_date)}**).
            - **ربط الأسعار:** تُربط المؤشرات المناخية لكل منطقة بالشهر نفسه مع أسعار السلع القومية من CAPMAS.
            - **القيود:** أسعار CAPMAS تمثل متوسطات على مستوى الجمهورية وليست أسعاراً خاصة بكل محافظة، لذا فإن تغيير المنطقة يحدّث بيانات ورسوم الطقس الإقليمي فقط، والارتباطات استكشافية لا تعزل تأثير الطقس عن المواسم أو الصدمات الاقتصادية.
            """
        )
    else:
        st.markdown(
            f"""
            - **Regional Climate Coverage:** Monthly Open-Meteo climate aggregates (mean, maximum, and minimum temperature, total precipitation, mean relative humidity, heatwave days ≥ 35°C, and cold days ≤ 7°C) across 4 strategic Egyptian regions — **Greater Cairo**, **West Delta (Beheira)**, **East Delta (Sharqia)**, and **Upper Egypt (Minya)** (**{earliest_date.strftime('%b %Y')} – {latest_date.strftime('%b %Y')}**).
            - **Price Alignment:** Monthly regional climate indicators are aligned chronologically by calendar month with national CAPMAS retail commodity prices.
            - **Limitations:** CAPMAS commodity prices represent national monthly averages across Egypt rather than governorate-level retail quotes; therefore changing the selected region updates regional climate charts while the commodity price series remains national. Scatter correlations are exploratory and do not isolate weather effects from seasonality or macroeconomic shocks.
            """
        )

footer(t("FoodWise Egypt • Food Price Intelligence Platform", "فود وايز مصر • منصة ذكاء أسعار الغذاء"))
