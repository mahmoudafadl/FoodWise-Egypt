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

from i18n import (
    DIRECTION_AR,
    DRIVER_AR,
    RISK_AR,
    build_item_ar_map,
    cat_label,
    fmt_month,
    is_ar,
    item_label,
    localize_ar_explanation,
    t,
)
from sidebar import render_sidebar
from src import live_api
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
    page_title=t("Price Forecast | FoodWise Egypt", "توقعات الأسعار | فود وايز مصر"),
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)
render_sidebar()
apply_theme()
ar = is_ar()


def render_history_and_forecast_chart(
    hist_df: pd.DataFrame,
    forecast_date: pd.Timestamp,
    predicted_price: float | None,
    low_price: float | None,
    high_price: float | None,
) -> go.Figure:
    """Last 12 months of actual prices and next-month forecast with its 80% error range."""
    unit_lbl = t("EGP", "جنيه")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_df["date"],
            y=hist_df["price"],
            name=t("Actual / Baseline price", "السعر الفعلي / الأساسي"),
            mode="lines+markers",
            line=dict(color=INK, width=2.8, shape="spline", smoothing=0.35),
            marker=dict(size=7, color=INK, line=dict(color="#fff", width=1.5)),
            hovertemplate=f"<b>%{{x|%b %Y}}</b><br>{t('Price', 'السعر')}: <b>%{{y:.2f}} {unit_lbl}</b><extra></extra>",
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
                name=t("Forecast (next month)", "التوقع (الشهر القادم)"),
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
                hovertemplate=f"<b>%{{x|%b %Y}}</b><br>{t('Forecast', 'التوقع')}: <b>%{{y:.2f}} {unit_lbl}</b><extra></extra>",
            )
        )
        fig.add_vrect(
            x0=last_date,
            x1=forecast_date + pd.DateOffset(days=15),
            fillcolor="rgba(255, 90, 31, 0.10)",
            line_width=0,
            annotation_text=t("FORECAST", "التوقع"),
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
        xaxis=dict(title=t("Month", "الشهر"), showgrid=False, tickformat="%b %Y"),
        yaxis=dict(title=t("Price (EGP)", "السعر (جنيه)"), range=[max(0.0, y_min - pad), y_max + pad], zeroline=False),
    )
    return style_chart(fig, height=320)


def render_drivers_chart(drivers_df: pd.DataFrame) -> go.Figure:
    """Horizontal bars: contribution of each driver group to the predicted monthly change (% points)."""
    disp = drivers_df.copy()
    if is_ar():
        disp["Driver"] = disp["Driver"].map(lambda d: DRIVER_AR.get(d, d))
    colors = [ORANGE if v >= 0 else INK for v in disp["Value"]]
    unit_pp = t("pp", "نقطة مئوية")
    fig = go.Figure(
        go.Bar(
            x=disp["Value"],
            y=disp["Driver"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}%" for v in disp["Value"]],
            customdata=[f"{v:+.3f} {unit_pp}" for v in disp["Value"]],
            textposition="outside",
            hovertemplate=f"<b>%{{y}}</b><br>{t('Contribution', 'المساهمة')}: <b>%{{customdata}}</b><extra></extra>",
        )
    )
    bound = max(float(disp["Value"].abs().max()), 0.5) * 1.25
    fig.add_vline(x=0, line_width=1, line_color="#C4C4C8")
    fig.update_layout(
        margin=dict(l=10, r=28, t=12, b=12),
        showlegend=False,
        xaxis=dict(
            title=t("Contribution to predicted monthly change (% points)", "المساهمة في التغير الشهري المتوقع (نقطة مئوية)"),
            range=[-bound, bound],
            zeroline=False,
        ),
        yaxis=dict(title=None, showgrid=False, autorange="reversed"),
    )
    return style_chart(fig, height=250)


def render_backtest_chart(bt: pd.DataFrame) -> go.Figure:
    """Predicted vs real monthly change for past months (out-of-sample)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=bt["forecast_month"],
            y=bt["actual_next_change"],
            name=t("Real change", "التغير الفعلي"),
            mode="lines+markers",
            line=dict(color=INK, width=2.4),
            marker=dict(size=7),
            hovertemplate=f"<b>%{{x|%b %Y}}</b><br>{t('Real', 'الفعلي')}: <b>%{{y:.1f}}%</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bt["forecast_month"],
            y=bt["pred_mom_pct"],
            name=t("Model forecast", "توقع النموذج"),
            mode="lines+markers",
            line=dict(color=ORANGE, width=2.4, dash="dot"),
            marker=dict(size=7),
            hovertemplate=f"<b>%{{x|%b %Y}}</b><br>{t('Forecast', 'التوقع')}: <b>%{{y:.1f}}%</b><extra></extra>",
        )
    )
    fig.add_hline(y=0, line_width=1, line_color="#C4C4C8")
    fig.update_layout(
        margin=dict(l=12, r=12, t=28, b=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title=None, showgrid=False, tickformat="%b %Y"),
        yaxis=dict(title=t("Monthly change (%)", "التغير الشهري (%)"), zeroline=False),
    )
    return style_chart(fig, height=270)


# ---------------------------------------------------------------------------
# Page Execution
# ---------------------------------------------------------------------------
raw_df = load_master_data()
if raw_df.empty:
    hero(
        t("🔮 AI PRICE FORECASTING", "🔮 التنبؤ الذكي بالأسعار"),
        t("Price <span>Forecast</span>", "توقعات <span>الأسعار</span>"),
        t("Forecast next-month food prices and understand the main drivers.", "توقع أسعار السلع للشهر القادم وفهم أبرز المحركات المؤثرة."),
    )
    st.warning(t("Market dataset is currently unavailable. Please ensure the data pipeline has completed.", "بيانات السوق غير متاحة حالياً."))
    st.stop()

item_ar_map = build_item_ar_map(raw_df)
summary = load_risk_summary()
alerts = load_alerts()
config = load_risk_config()

latest_date = raw_df["date"].max()
forecast_date = latest_date + pd.DateOffset(months=1)
if not summary.empty:
    forecast_date = pd.Timestamp(summary["forecast_month"].iloc[0])
forecast_label = fmt_month(forecast_date)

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

sel_name = st.session_state["pf_commodity"]
sel_disp = item_label(sel_name, item_ar_map)
commodity_full = raw_df[raw_df["filter_en"] == sel_name].sort_values("date").copy()
commodity_full["mom_pct"] = commodity_full["price"].pct_change() * 100.0
hist_12m = commodity_full.tail(12).copy()
current_price = float(commodity_full["price"].iloc[-1])
item_id = int(commodity_full["filter_id"].iloc[-1])

item_forecast = summary[summary["filter_en"] == sel_name] if not summary.empty else summary
has_forecast = len(item_forecast) == 1
fc = item_forecast.iloc[0] if has_forecast else None

if has_forecast:
    export_df = item_forecast.drop(columns=["explanation"])
    export_label = t("Export forecast", "تصدير التوقع")
    export_name = f"foodwise_forecast_{sel_name.lower().replace(' ', '_')}_{forecast_date.strftime('%Y_%m')}.csv"
else:
    export_df = hist_12m[["date", "filter_en", "category_en", "price", "mom_pct"]]
    export_label = t("Export history", "تصدير السجل")
    export_name = f"foodwise_price_history_{sel_name.lower().replace(' ', '_')}_{latest_date.strftime('%Y_%m')}.csv"

page_header(
    badge=t("🔮 AI PRICE FORECASTING", "🔮 التنبؤ الذكي بالأسعار"),
    title=t("Price <span>Forecast</span>", "توقعات <span>الأسعار</span>"),
    subtitle=t("Forecast next-month food prices and understand the main drivers.", "توقع أسعار الشهر القادم واكتشف أهم العوامل المؤثرة في التوقع."),
    export_label=export_label,
    export_data=export_df.to_csv(index=False).encode("utf-8"),
    export_filename=export_name,
)

if has_forecast:
    st.info(
        t(
            f"**Forecast for {forecast_label}**, based on official CAPMAS history (through Jun 2026) "
            f"and macro-aligned model continuation up to **{latest_date.strftime('%B %Y')}** "
            "from the automated monthly forecasting pipeline.",
            f"**توقع شهر {forecast_label}** مبني على بيانات التعبئة والإحصاء الرسمية (حتى يونيو 2026) والتكملة المتوافقة مع الاقتصاد والطقس حتى **{fmt_month(latest_date)}** عبر منظومة التنبؤ الشهرية الآلية.",
        ),
        icon=":material/info:",
    )
else:
    st.warning(
        t("**Forecasts are currently unavailable.** Historical prices are still shown below.", "**التوقعات غير متاحة حالياً.** الأسعار التاريخية معروضة بالأسفل."),
        icon=":material/warning:",
    )

live_status = live_api.get_live_collection_status()
fallback_usd = float(raw_df.sort_values("date")["usd_sell_end"].iloc[-1])
fallback_temp = float(raw_df.sort_values("date")["cairo_temp_mean"].iloc[-1])
live_usd, usd_src = live_api.get_current_usd(fallback_usd)
live_wx, wx_src = live_api.get_region_forecast(30.0444, 31.2357, fallback_temp)

with st.expander(t("Live API & Daily Collection Status (toward next month's forecast)", "حالة البيانات الحية والتجميع اليومي (للتحديث الشهري القادم)"), expanded=False):
    lc1, lc2, lc3 = st.columns(3)
    lc1.metric(t("Live USD/EGP", "سعر الدولار اللحظي"), f"{live_usd:.2f} " + t("EGP", "جنيه"), usd_src, delta_color="off")
    lc2.metric(t("Cairo 14-Day Max Temp", "توقع حرارة القاهرة (14 يوم)"), f"{live_wx:.1f} °C", wx_src, delta_color="off")
    lc3.metric(
        t("Daily Live Observations Collected", "الأيام المجمّعة يومياً"),
        t(f"{live_status['usd_days']} USD · {live_status['weather_days']} Weather days", f"{live_status['usd_days']} دولار · {live_status['weather_days']} طقس"),
        t("Latest: ", "الأحدث: ") + str(live_status["weather_latest_date"] or t("Not collected yet", "لم يتم التجميع بعد")),
        delta_color="off",
    )
    st.caption(
        t(
            "Our automated daily pipeline captures live USD/EGP exchange rates and 4-region agricultural weather, aggregates them at month-end, and refreshes next-month forecasts and risk levels.",
            "تقوم المنظومة الآلية بسحب سعر الصرف والطقس اليومي للـ 4 مناطق يومياً، ثم تجميعها في نهاية الشهر لتحديث التوقعات ومستويات الخطر للشهر الجديد.",
        )
    )

with card("pf_filters"):
    f1, f2, f3, f4, f5 = st.columns([1.6, 1.3, 1.3, 1.0, 0.85], vertical_alignment="bottom")
    with f1:
        selected_commodity: str = st.selectbox(
            t("Commodity", "السلعة"),
            options=commodity_options,
            format_func=lambda x: item_label(x, item_ar_map),
            key="pf_commodity",
        )
    with f2:
        selected_category: str = st.selectbox(
            t("Category (optional)", "الفئة (اختياري)"),
            options=categories_list,
            format_func=lambda c: t("All categories", "كل الفئات") if c == "All categories" else cat_label(c),
            key="pf_category",
        )
    with f3:
        st.caption(t("Forecast target month", "الشهر المستهدف للتوقع"))
        st.markdown(f"**{forecast_label}**")
    with f4:
        st.caption(t("Forecast horizon", "أفق التوقع"))
        st.markdown(t("**1 month ahead**", "**شهر واحد للأمام**"))
    with f5:
        st.button(t("Reset filters", "إعادة الضبط"), key="reset_filters", on_click=_reset_filters, width="stretch")

egp_u = t("EGP", "جنيه")
with card("pf_outlook"):
    card_header(
        sel_disp,
        t(
            f"NEXT-MONTH OUTLOOK · Target: {forecast_label} (from {latest_date.strftime('%b %Y')} baseline)",
            f"توقعات الشهر القادم · المستهدف: {forecast_label} (انطلاقاً من {fmt_month(latest_date)})",
        ),
        badge=t(f"FORECAST FOR {forecast_label.upper()}", f"توقع {forecast_label}") if has_forecast else t("FORECAST UNAVAILABLE", "التوقع غير متاح"),
        badge_variant="lime" if has_forecast else "orange",
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    kpi(k1, t("Current Price (EGP)", "السعر الحالي"), f"{current_price:.2f} {egp_u}", f"{fmt_month(latest_date, short=True)} · " + t("Latest baseline price", "أحدث سعر أساسي"), INK)
    if has_forecast:
        level = str(fc["risk_level"])
        level_disp = RISK_AR.get(level, level) if ar else level
        dir_str = str(fc["direction"])
        dir_disp = DIRECTION_AR.get(dir_str, dir_str) if ar else dir_str
        level_rate = config.get("risk_validation_test_periods", {}).get(level, {}).get("surge_rate")
        level_note = (
            t(
                f"In past tests a surge followed in {level_rate:.0%} of {level} cases",
                f"تاريخياً تبع هذا المستوى قفزة سعرية في {level_rate:.0%} من الحالات",
            )
            if level_rate is not None
            else t("Based on the forecast size", "بناءً على حجم التغير المتوقع")
        )
        kpi(
            k2,
            t("Forecasted Price (EGP)", "السعر المتوقع"),
            f"{fc['pred_price']:.2f} {egp_u}",
            t(
                f"{forecast_label} · Likely range {fc['range_low_price']:.2f} to {fc['range_high_price']:.2f}",
                f"{forecast_label} · النطاق المحتمل {fc['range_low_price']:.2f} إلى {fc['range_high_price']:.2f}",
            ),
            ORANGE,
        )
        kpi(
            k3,
            t("Predicted Monthly Change (MoM %)", "نسبة التغير المتوقعة"),
            f"{fc['pred_mom_pct']:+.1f}%",
            f"{dir_disp} · " + t("Range", "النطاق") + f" {fc['range_low_pct']:+.1f}% " + t("to", "إلى") + f" {fc['range_high_pct']:+.1f}%",
            ORANGE if dir_str == "Up" else (LIME if dir_str == "Down" else INK_2),
        )
        kpi(k4, t("Price Surge Risk", "مستوى خطر الارتفاع"), level_disp, level_note, LIME if level == "Low" else ORANGE)
    else:
        kpi(k2, t("Forecasted Price (EGP)", "السعر المتوقع"), t("Unavailable", "غير متاح"), t(f"{forecast_label} · Pending monthly forecast run", "بانتظار تشغيل المنظومة"), INK_2)
        kpi(k3, t("Predicted Monthly Change (MoM %)", "نسبة التغير المتوقعة"), t("Unavailable", "غير متاح"), t("Model outputs not found", "النتائج غير متوفرة"), INK_2)
        kpi(k4, t("Price Surge Risk", "مستوى خطر الارتفاع"), t("Unavailable", "غير متاح"), t("Model outputs not found", "النتائج غير متوفرة"), INK_2)

    if has_forecast:
        st.info(localize_ar_explanation(fc) if ar else fc["explanation"], icon=":material/lightbulb:")
        if bool(fc["unusual_change"]) or bool(fc["strange_month"]):
            parts = []
            if bool(fc["unusual_change"]):
                parts.append(
                    t(
                        f"this month's price change ({fc['change_this_month']:+.1f}%) is unusual for this item (Z = {fc['z_score']:+.1f})",
                        f"التغير الشهري الأخير ({fc['change_this_month']:+.1f}%) غير معتاد لهذه السلعة (Z = {fc['z_score']:+.1f})",
                    )
                )
            if bool(fc["strange_month"]):
                parts.append(t("the Isolation Forest flags the recent pattern as strange", "نموذج كشف الشذوذ رصد نمطاً غير مألوف مؤخراً"))
            st.warning(t("Alert: ", "تنبيه: ") + t(" and ", " و").join(parts) + ".", icon=":material/warning:")

with card("pf_chart"):
    card_header(
        t("Historical Monthly Prices", "الأسعار الشهرية التاريخية والتوقع"),
        t(
            f"{sel_disp} · Last {len(hist_12m)} months of prices (EGP) · Forecast: {forecast_label}",
            f"{sel_disp} · آخر {len(hist_12m)} شهراً (جنيه) · التوقع: {forecast_label}",
        ),
        badge=t("ACTUAL + FORECAST", "السجل + التوقع") if has_forecast else t("ACTUAL HISTORY", "السجل التاريخي"),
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
        st.caption(
            t(
                "The orange bar is the likely range (80% of past forecast errors fell inside a range of this size). It is a rough guide, not a guarantee.",
                "الشريط البرتقالي يمثل النطاق المحتمل (80% من أخطاء التوقعات السابقة وقعت داخل هذا المدى)، وهو مؤشر استرشادي وليس ضماناً.",
            )
        )

    with st.expander(t("View historical price values", "عرض قيم الأسعار التاريخية")):
        hist_tbl = hist_12m[["date", "price", "mom_pct"]].copy()
        hist_tbl["Month"] = pd.to_datetime(hist_tbl["date"]).map(lambda d: fmt_month(d, short=True))
        p_col = t("Actual Price (EGP)", "السعر (جنيه)")
        m_col = t("MoM Change (%)", "التغير الشهري (%)")
        hist_tbl = hist_tbl.rename(columns={"price": p_col, "mom_pct": m_col, "Month": t("Month", "الشهر")})[
            [t("Month", "الشهر"), p_col, m_col]
        ]
        st.dataframe(
            hist_tbl,
            hide_index=True,
            width="stretch",
            column_config={
                p_col: st.column_config.NumberColumn(p_col, format="%.2f"),
                m_col: st.column_config.NumberColumn(m_col, format="%+.1f%%"),
            },
        )

    with st.expander(t("How accurate was the model for this item? Backtest (last 12 forecasts)", "مدى دقة النموذج لهذه السلعة (اختبار آخر 12 توقعاً سابقاً)")):
        backtest = pd.DataFrame()
        if not alerts.empty:
            backtest = alerts[(alerts["filter_id"] == item_id) & (alerts["source"] == "backtest")].sort_values("date").tail(12)
        if backtest.empty:
            st.info(t("No backtest rows are available for this item.", "لا تتوفر سجلات اختبار تاريخي لهذه السلعة."))
        else:
            st.plotly_chart(render_backtest_chart(backtest), width="stretch", config={"displayModeBar": False})
            mae = (backtest["actual_next_change"] - backtest["pred_mom_pct"]).abs().mean()
            st.caption(
                t(
                    f"Average error over these {len(backtest)} months: {mae:.1f} percentage points. Each forecast was made out-of-sample.",
                    f"متوسط الخطأ خلال هذه الـ {len(backtest)} شهراً: {mae:.1f} نقطة مئوية (توقعات خارج عينة التدريب).",
                )
            )

with card("pf_drivers"):
    card_header(
        t("Top Factors Affecting Predicted Monthly Change", "أبرز العوامل المؤثرة في التغير المتوقع"),
        t("SHAP contributions to the predicted MoM % change, grouped into readable drivers.", "مساهمة كل مجموعة عوامل في نسبة التغير المتوقعة باستخدام تحليل SHAP."),
        badge="SHAP XAI" if has_forecast else t("UNAVAILABLE", "غير متاح"),
        badge_variant="lime" if has_forecast else "neutral",
    )
    if has_forecast:
        drivers_df = pd.DataFrame(
            [{"Driver": fc[f"driver_{k}"], "Value": float(fc[f"driver_{k}_value"])} for k in (1, 2, 3)]
        )
        st.plotly_chart(render_drivers_chart(drivers_df), width="stretch", config={"displayModeBar": False})
        st.caption(
            t(
                "The three largest groups. This explains why the model produced this forecast; it does not prove causal drivers.",
                "أكبر 3 مجموعات مؤثرة. يوضح هذا الرسم سبب تقدير النموذج لهذا الرقم ولا يثبت علاقة سببية مباشرة.",
            )
        )
    else:
        st.info(t("Driver explanations will appear once the monthly forecasting pipeline runs.", "ستظهر تفسيرات العوامل بعد تشغيل منظومة التنبؤ الشهرية."), icon=":material/info:")

with st.expander(t("Methodology & Forecasting Notes", "منهجية التنبؤ وملاحظات النموذج")):
    if ar:
        st.markdown(
            f"""
            - **الشهر المستهدف:** {forecast_label}، أي شهر واحد بعد أحدث بيانات السوق ({fmt_month(latest_date)}).
            - **المنظومة الشهرية الآلية:** يتم تحديث التوقعات ونطاق الخطأ ومستويات الخطر وتفسيرات العوامل تلقائياً كل شهر عند اكتمال البيانات.
            - **تصنيف الاتجاه:** *صعود* أو *هبوط* إذا كان التغير المتوقع 1% فأكثر، وإلا *مستقر*.
            - **مستوى الخطر:** يرتّب التغير المتوقع مقارنةً بالتوقعات التاريخية (**أعلى 10% = مرتفع**، **الـ 20% التالية = متوسط**)، بحدود منفصلة للخضر والفاكهة.
            - **النطاق المحتمل (80%):** محسوب من المئين الـ 10 والـ 90 لأخطاء التوقع السابقة، بشكل منفصل للخضر والفاكهة عن باقي السلع.
            - **محركات التوقع (SHAP XAI):** تقسّم مساهمة العوامل إلى 6 مجموعات واضحة (الموسمية، اتجاه السعر الأخير، طبيعة السلعة، الطقس، التضخم، سعر الصرف).
            """
        )
    else:
        st.markdown(
            f"""
            - **Forecast Target:** {forecast_label}, one month ahead of the latest market baseline ({latest_date.strftime('%B %Y')}).
            - **Automated Monthly Pipeline:** Forecasts, likely error ranges, risk levels, historical out-of-sample backtests, and driver explanations are refreshed automatically each month as new market, macro, and climate data arrive.
            - **Direction Classification:** Marked *Up* or *Down* when the predicted change is at least ±1 percentage point; otherwise *Stable*.
            - **Risk Level:** Ranks the predicted price increase against historical out-of-sample forecasts (**top 10% = High**, **next 20% = Medium**), calibrated separately for *Vegetables & Fruits* and other commodities.
            - **Likely Range (80% Interval):** Derived from the 10th to 90th percentiles of historical out-of-sample forecast errors, separately for *Vegetables & Fruits* and other items.
            - **Forecast Drivers (SHAP XAI):** Explains how much each of six readable driver groups (*Seasonality*, *Recent price trend*, *Item identity*, *Weather*, *Inflation*, and *Exchange rate*) contributed to the model's prediction.
            """
        )

footer(t("FoodWise Egypt • Food Price Intelligence Platform", "فود وايز مصر • منصة ذكاء أسعار الغذاء"))
