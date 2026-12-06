"""Alerts & Risk page for the FoodWise Egypt Streamlit dashboard."""
from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from i18n import DIRECTION_AR, RISK_AR, build_item_ar_map, cat_label, fmt_month, is_ar, item_label, t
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
from utils import load_alerts, load_master_data, load_risk_config, load_risk_summary

st.set_page_config(
    page_title=t("Alerts & Risk | FoodWise Egypt", "التنبيهات والمخاطر | فود وايز مصر"),
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded",
)
render_sidebar()
apply_theme()
ar = is_ar()

RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def alert_reason(row: pd.Series) -> str:
    """One readable sentence explaining why a row is an alert."""
    parts = []
    lvl = str(row["risk_level"])
    if lvl in ("High", "Medium"):
        if is_ar():
            parts.append(f"خطر {RISK_AR.get(lvl, lvl)}: توقع {row['pred_mom_pct']:+.1f}% الشهر القادم")
        else:
            parts.append(f"{lvl} risk: forecast {row['pred_mom_pct']:+.1f}% next month")
    if bool(row["unusual_change"]):
        if is_ar():
            parts.append(f"تغير غير معتاد هذا الشهر ({row['change_this_month']:+.1f}%، Z = {row['z_score']:+.1f})")
        else:
            parts.append(f"unusual change this month ({row['change_this_month']:+.1f}%, Z = {row['z_score']:+.1f})")
    if bool(row["strange_month"]):
        parts.append(t("strange recent pattern (Isolation Forest)", "نمط غير مألوف مؤخراً (Isolation Forest)"))
    return t("; ", "؛ ").join(parts) if parts else t("No alert", "لا يوجد تنبيه")


def render_trend_chart(window: pd.DataFrame) -> go.Figure:
    """Monthly number of High and Medium risk signals (forecast made that month)."""
    counts = (
        window[window["risk_level"].isin(["High", "Medium"])]
        .groupby(["date", "risk_level"]).size().unstack(fill_value=0)
        .reindex(sorted(window["date"].unique()), fill_value=0)
    )
    fig = go.Figure()
    for level, color in [("High", ORANGE), ("Medium", ORANGE_SOFT)]:
        lbl = RISK_AR.get(level, level) if is_ar() else level
        values = counts[level] if level in counts else pd.Series(0, index=counts.index)
        fig.add_trace(
            go.Bar(
                x=counts.index,
                y=values,
                name=lbl,
                marker_color=color,
                hovertemplate=f"<b>%{{x|%b %Y}}</b><br>{lbl}: <b>%{{y}}</b><extra></extra>",
            )
        )
    fig.update_layout(
        barmode="stack",
        margin=dict(l=12, r=12, t=28, b=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title=t("Month the forecast was made", "شهر صدور التوقع"), showgrid=False, tickformat="%b %Y"),
        yaxis=dict(title=t("Items", "عدد السلع"), zeroline=False),
    )
    return style_chart(fig, height=290)


def render_anomaly_chart(item_rows: pd.DataFrame, name_disp: str) -> go.Figure:
    """Price history with markers on months flagged as unusual."""
    unit_lbl = t("EGP", "جنيه")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=item_rows["date"],
            y=item_rows["price"],
            name=f"{name_disp} ({unit_lbl})",
            mode="lines+markers",
            line=dict(color=INK, width=2.4),
            marker=dict(size=4.5, color=INK),
            hovertemplate=f"<b>%{{x|%b %Y}}</b><br>{t('Price', 'السعر')}: <b>%{{y:.2f}} {unit_lbl}</b><extra></extra>",
        )
    )
    unusual = item_rows[item_rows["unusual_change"]]
    fig.add_trace(
        go.Scatter(
            x=unusual["date"],
            y=unusual["price"],
            name=t("Unusual change (Z-score)", "تغير غير معتاد (Z-score)"),
            mode="markers",
            marker=dict(size=11, color=ORANGE, symbol="diamond", line=dict(color="#fff", width=1.5)),
            hovertemplate=f"<b>%{{x|%b %Y}}</b><br>{t('Unusual change this month', 'تغير غير معتاد')}<extra></extra>",
        )
    )
    strange = item_rows[item_rows["strange_month"]]
    fig.add_trace(
        go.Scatter(
            x=strange["date"],
            y=strange["price"],
            name=t("Strange pattern (Isolation Forest)", "نمط غير مألوف (Isolation Forest)"),
            mode="markers",
            marker=dict(size=10, color=INK, symbol="x", line=dict(color=INK, width=2)),
            hovertemplate=f"<b>%{{x|%b %Y}}</b><br>{t('Strange recent pattern', 'نمط غير مألوف')}<extra></extra>",
        )
    )
    y_min = float(item_rows["price"].min())
    y_max = float(item_rows["price"].max())
    pad = max((y_max - y_min) * 0.14, 1.0)
    fig.update_layout(
        margin=dict(l=12, r=12, t=32, b=12),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title=t("Month", "الشهر"), showgrid=False, tickformat="%b %Y"),
        yaxis=dict(title=t("Price (EGP)", "السعر (جنيه)"), range=[max(0.0, y_min - pad), y_max + pad], zeroline=False),
    )
    return style_chart(fig, height=295)


# ---------------------------------------------------------------------------
# Page Execution
# ---------------------------------------------------------------------------
alerts = load_alerts()
summary = load_risk_summary()
config = load_risk_config()
raw_master = load_master_data()
item_ar_map = build_item_ar_map(raw_master)

if alerts.empty or summary.empty:
    hero(
        t("⚠️ ANOMALY & RISK MONITORING", "⚠️ رصد الشذوذ والمخاطر"),
        t("Alerts & <span>Risk</span>", "التنبيهات <span>والمخاطر</span>"),
        t("Monitor unusual price movements and food market risk.", "راقب التحركات السعرية غير المعتادة ومخاطر سوق الغذاء."),
    )
    st.warning(t("Risk & alert forecasts are currently unavailable. Please ensure the monthly risk pipeline has completed.", "بيانات التنبيهات والمخاطر غير متاحة حالياً."))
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
    st.session_state.pop("ar_review_comm", None)


def _sync_manual_dates() -> None:
    if st.session_state["ar_start"] > st.session_state["ar_end"]:
        st.session_state["ar_end"] = st.session_state["ar_start"]


def _month_label(d: pd.Timestamp) -> str:
    base = fmt_month(d)
    if d != latest_date:
        return base
    next_lbl = fmt_month(d + pd.DateOffset(months=1), short=True)
    return f"{base} " + t(f"(forecasts {next_lbl})", f"(توقع {next_lbl})")


active_cat = st.session_state["ar_category"]
if active_cat == "All categories":
    commodity_options = all_commodities
else:
    commodity_options = ["All commodities"] + sorted(alerts.loc[alerts["category_en"] == active_cat, "filter_en"].unique().tolist())
if st.session_state["ar_commodity"] not in commodity_options:
    st.session_state["ar_commodity"] = "All commodities"

exp_snapshot = alerts[alerts["date"] == st.session_state["ar_end"]].copy()
if st.session_state["ar_category"] != "All categories":
    exp_snapshot = exp_snapshot[exp_snapshot["category_en"] == st.session_state["ar_category"]]
if st.session_state["ar_commodity"] != "All commodities":
    exp_snapshot = exp_snapshot[exp_snapshot["filter_en"] == st.session_state["ar_commodity"]]
if st.session_state["ar_risk"] != "All risk levels":
    exp_snapshot = exp_snapshot[exp_snapshot["risk_level"] == st.session_state["ar_risk"]]

page_header(
    badge=t("⚠️ ANOMALY & RISK MONITORING", "⚠️ رصد الشذوذ والمخاطر"),
    title=t("Alerts & <span>Risk</span>", "التنبيهات <span>والمخاطر</span>"),
    subtitle=t("Monitor unusual price movements and food market risk.", "راقب التحركات السعرية غير المعتادة ومؤشرات الإنذار المبكر."),
    export_label=t("Export snapshot", "تصدير اللقطة"),
    export_data=exp_snapshot.to_csv(index=False).encode("utf-8"),
    export_filename=f"foodwise_risk_snapshot_{st.session_state['ar_end'].strftime('%Y_%m')}.csv",
)

st.info(
    t(
        f"Risk levels come from the model's next-month forecast (separate cutoffs for Vegetables & Fruits and other items). "
        f"Unusual changes use a Z-score against the item's last 12 months, and strange patterns use an Isolation Forest. "
        f"History starts in {earliest_date.strftime('%B %Y')}; the latest month ({latest_date.strftime('%B %Y')}) is the live forecast for "
        f"{(latest_date + pd.DateOffset(months=1)).strftime('%B %Y')}.",
        f"مستويات الخطر مبنية على توقع الشهر التالي (بحدود منفصلة للخضر والفاكهة عن باقي السلع). "
        f"تعتمد التغيرات غير المعتادة على معامل Z مقارنةً بآخر 12 شهراً، وتستخدم خوارزمية Isolation Forest لكشف الأنماط الغريبة. "
        f"أحدث شهر ({fmt_month(latest_date)}) يمثل التوقع الحالي لشهر {fmt_month(latest_date + pd.DateOffset(months=1))}.",
    ),
    icon=":material/info:",
)

with card("ar_filters"):
    f1, f2, f3, f4, f5, f6 = st.columns([1.15, 1.3, 1.35, 1.25, 1.25, 0.85], vertical_alignment="bottom")
    with f1:
        selected_risk: str = st.selectbox(
            t("Risk level", "مستوى الخطر"),
            options=risk_options,
            format_func=lambda r: t("All risk levels", "كل المستويات") if r == "All risk levels" else (RISK_AR.get(r, r) if ar else r),
            key="ar_risk",
        )
    with f2:
        selected_category: str = st.selectbox(
            t("Category", "الفئة"),
            options=categories_list,
            format_func=lambda c: t("All categories", "كل الفئات") if c == "All categories" else cat_label(c),
            key="ar_category",
        )
    with f3:
        selected_commodity: str = st.selectbox(
            t("Commodity (optional)", "السلعة (اختياري)"),
            options=commodity_options,
            format_func=lambda x: t("All commodities", "كل السلع") if x == "All commodities" else item_label(x, item_ar_map),
            key="ar_commodity",
        )
    with f4:
        start_date: pd.Timestamp = st.selectbox(t("Date range (from)", "من شهر"), options=all_dates, format_func=_month_label, key="ar_start", on_change=_sync_manual_dates)
    with f5:
        end_date: pd.Timestamp = st.selectbox(t("Date range (to)", "إلى شهر"), options=all_dates, format_func=_month_label, key="ar_end", on_change=_sync_manual_dates)
    with f6:
        st.button(t("Reset filters", "إعادة الضبط"), key="reset_filters", on_click=_reset_filters, width="stretch")

    c_l, c_r = st.columns([4, 1.6])
    with c_l:
        st.caption(t("Category, commodity and date filters update the scope below. The snapshot shows the month selected in 'Date range (to)'.", "تحدّث الفلاتر النطاق بالكامل، وتعرض اللقطة الشهر المختار في 'إلى شهر'."))
    with c_r:
        st.caption(t("Snapshot month: ", "شهر اللقطة: ") + fmt_month(end_date, short=True))

scoped_window = alerts[(alerts["date"] >= start_date) & (alerts["date"] <= end_date)].copy()
if selected_category != "All categories":
    scoped_window = scoped_window[scoped_window["category_en"] == selected_category]
if selected_commodity != "All commodities":
    scoped_window = scoped_window[scoped_window["filter_en"] == selected_commodity]

snapshot_df = scoped_window[scoped_window["date"] == end_date].copy()
if snapshot_df.empty:
    st.warning(t("No observations match the selected filters.", "لا توجد نتائج مطابقة للفلاتر المختارة."))
    st.stop()

forecast_about = snapshot_df["forecast_month"].iloc[0]

section_header(
    t("Current risk snapshot", "لقطة المخاطر الحالية"),
    t(
        f"Forecast made in {end_date.strftime('%B %Y')} for {forecast_about.strftime('%B %Y')} · {snapshot_df['filter_id'].nunique()} commodities in scope",
        f"توقع صادر في {fmt_month(end_date)} لشهر {fmt_month(forecast_about)} · {snapshot_df['filter_id'].nunique()} سلعة",
    ),
)

high_snapshot = snapshot_df[snapshot_df["risk_level"] == "High"]
n_active_alerts = len(high_snapshot)
n_anomalies = int(snapshot_df["unusual_change"].sum())
n_attention_cats = int(snapshot_df[snapshot_df["risk_level"].isin(["Medium", "High"])]["category_en"].nunique())
n_scope_cats = int(snapshot_df["category_en"].nunique())

k1, k2, k3, k4 = st.columns(4, gap="medium")
kpi(k1, t("Active Alerts", "التنبيهات المرتفعة"), str(n_active_alerts), t(f"High-risk signals · {end_date.strftime('%b %Y')}", f"إشارات خطر مرتفع · {fmt_month(end_date)}"), ORANGE if n_active_alerts > 0 else LIME)
kpi(k2, t("High-Risk Commodities", "سلع عالية الخطورة"), str(int(high_snapshot["filter_id"].nunique())), t(f"of {snapshot_df['filter_id'].nunique()} monitored", f"من أصل {snapshot_df['filter_id'].nunique()} سلعة"), ORANGE if n_active_alerts > 0 else LIME)
kpi(k3, t("Price Anomalies", "تحركات سعرية شاذة"), str(n_anomalies), t("Unusual change this month (|Z| ≥ 2)", "تغير غير معتاد هذا الشهر (|Z| ≥ 2)"), INK)
kpi(k4, t("Categories Requiring Attention", "فئات تتطلب الانتباه"), str(n_attention_cats), t(f"Medium or High risk · out of {n_scope_cats} categories", f"خطر متوسط أو مرتفع · من أصل {n_scope_cats} فئات"), INK_2)

with card("ar_summary"):
    card_header(
        t("Risk summary", "ملخص توزيع المخاطر"),
        t(f"Commodity risk distribution for the forecast made in {end_date.strftime('%B %Y')}", f"توزيع مخاطر السلع للتوقع الصادر في {fmt_month(end_date)}"),
        badge=t("MODEL RISK", "مخاطر النموذج"),
        badge_variant="lime",
    )
    total_n = max(len(snapshot_df), 1)
    low_n = int((snapshot_df["risk_level"] == "Low").sum())
    med_n = int((snapshot_df["risk_level"] == "Medium").sum())
    high_n = int((snapshot_df["risk_level"] == "High").sum())
    r1, r2, r3 = st.columns(3, gap="medium")
    kpi(r1, t("Low Risk", "خطر منخفض"), str(low_n), f"{(low_n / total_n) * 100:.0f}% " + t("of scope", "من النطاق"), LIME)
    kpi(r2, t("Medium Risk", "خطر متوسط"), str(med_n), f"{(med_n / total_n) * 100:.0f}% " + t("of scope", "من النطاق"), ORANGE_SOFT)
    kpi(r3, t("High Risk", "خطر مرتفع"), str(high_n), f"{(high_n / total_n) * 100:.0f}% " + t("of scope", "من النطاق"), ORANGE)
    if high_n == 0:
        st.caption(t("No item crosses the High cutoff this month. Medium items are the closest to it.", "لا توجد سلعة تتجاوز حد الخطر المرتفع هذا الشهر؛ السلع المتوسطة هي الأقرب للحد."))

with card("ar_table"):
    table_df = snapshot_df.copy()
    if selected_risk != "All risk levels":
        table_df = table_df[table_df["risk_level"] == selected_risk]

    t_l, t_r = st.columns([3.5, 1.5], vertical_alignment="center")
    with t_l:
        card_header(
            t("Alerts table", "جدول التنبيهات"),
            t(f"Alerts and reasons for the forecast made in {end_date.strftime('%B %Y')}", f"التنبيهات والأسباب للتوقع الصادر في {fmt_month(end_date)}"),
            badge=t(f"{len(table_df)} ROWS", f"{len(table_df)} صف"),
            badge_variant="ink",
        )
    with t_r:
        only_alerts = st.toggle(t("Only items with an alert", "إظهار السلع ذات التنبيه فقط"), key="ar_only_alerts")
    if only_alerts:
        table_df = table_df[table_df["is_alert"]]

    if table_df.empty:
        st.info(t("No alerts match the current filters. Turn off 'Only items with an alert' to see every item.", "لا توجد تنبيهات مطابقة؛ أوقف خيار 'السلع ذات التنبيه فقط' لعرض كل السلع."))
    else:
        table_df = table_df.assign(_order=table_df["risk_level"].map(RISK_ORDER)).sort_values(["_order", "pred_mom_pct"], ascending=[True, False])
        comm_vals = table_df["filter_en"].map(lambda x: item_label(x, item_ar_map)) if ar else table_df["filter_en"]
        cat_vals = table_df["category_en"].map(cat_label) if ar else table_df["category_en"]
        dir_vals = table_df["direction"].map(lambda d: DIRECTION_AR.get(d, d)) if ar else table_df["direction"]
        risk_vals = table_df["risk_level"].map(lambda r: RISK_AR.get(r, r)) if ar else table_df["risk_level"]

        c_price = t("Current Price (EGP)", "السعر الحالي (جنيه)")
        c_chg = t("This Month's Change (%)", "تغير الشهر الحالي (%)")
        c_fc = t("Forecast Next Month (%)", "توقع الشهر القادم (%)")
        display_alerts = pd.DataFrame(
            {
                t("Commodity", "السلعة"): comm_vals,
                t("Category", "الفئة"): cat_vals,
                c_price: table_df["price"],
                c_chg: table_df["change_this_month"],
                c_fc: table_df["pred_mom_pct"],
                t("Direction", "الاتجاه"): dir_vals,
                t("Risk Level", "مستوى الخطر"): risk_vals,
                t("Alert Reason", "سبب التنبيه"): table_df.apply(alert_reason, axis=1),
                t("Forecast Month", "شهر التوقع"): table_df["forecast_month"].map(lambda d: fmt_month(d, short=True)),
            }
        )
        st.dataframe(
            display_alerts,
            hide_index=True,
            width="stretch",
            height=400,
            column_config={
                c_price: st.column_config.NumberColumn(format="%.2f"),
                c_chg: st.column_config.NumberColumn(format="%+.1f%%"),
                c_fc: st.column_config.NumberColumn(format="%+.1f%%"),
            },
        )

bot_l, bot_r = st.columns([1.0, 1.0], gap="medium")

with bot_l:
    with card("ar_trend"):
        card_header(
            t("Risk alert trend", "تطور تنبيهات المخاطر"),
            t("Monthly count of High and Medium risk signals in the selected scope", "العدد الشهري لإشارات الخطر المرتفع والمتوسط"),
            badge=t("MODEL TREND", "اتجاه النموذج"),
            badge_variant="neutral",
        )
        st.plotly_chart(render_trend_chart(scoped_window), width="stretch", config={"displayModeBar": False})
        st.caption(t("Past months use out-of-sample forecasts and serve as a descriptive historical benchmark.", "الشهور السابقة تعتمد على توقعات خارج العينة كمرجع وصفي تاريخي."))

with bot_r:
    with card("ar_anomaly"):
        card_header(
            t("Price anomaly review", "مراجعة الشذوذ السعري"),
            t("Price history with months flagged as unusual", "تاريخ السعر مع تمييز الشهور ذات التحرك غير المعتاد"),
            badge=t("ANOMALY MARKERS", "مؤشرات الشذوذ"),
            badge_variant="ink",
        )
        review_options = sorted(snapshot_df["filter_en"].unique().tolist())
        if selected_commodity != "All commodities" and selected_commodity in review_options:
            default_review_comm = selected_commodity
            st.session_state["ar_review_comm"] = selected_commodity
        else:
            anom_counts = (
                scoped_window.assign(_anom=scoped_window["unusual_change"] | scoped_window["strange_month"])
                .groupby("filter_en")["_anom"]
                .sum()
                .to_dict()
            )
            snap_alerts = set(snapshot_df.loc[snapshot_df["is_alert"], "filter_en"].tolist())
            default_review_comm = max(
                review_options,
                key=lambda c: (int(anom_counts.get(c, 0)), c in snap_alerts, c == review_options[0]),
            )
        if "ar_review_comm" not in st.session_state or st.session_state["ar_review_comm"] not in review_options:
            st.session_state["ar_review_comm"] = default_review_comm

        review_comm = st.selectbox(
            t("Commodity under review", "السلعة قيد المراجعة"),
            options=review_options,
            format_func=lambda x: item_label(x, item_ar_map),
            key="ar_review_comm",
        )
        item_rows = scoped_window[scoped_window["filter_en"] == review_comm].sort_values("date")
        if item_rows.empty:
            st.info(t("No price observations available for the selected commodity and date range.", "لا توجد قراءات متاحة لهذه السلعة في النطاق المحدد."))
        else:
            st.plotly_chart(render_anomaly_chart(item_rows, item_label(review_comm, item_ar_map)), width="stretch", config={"displayModeBar": False})
            n_flagged = int((item_rows["unusual_change"] | item_rows["strange_month"]).sum())
            if n_flagged == 0:
                st.caption(
                    t(
                        "No Z-score or Isolation Forest anomaly flags were triggered for this commodity in the selected date range.",
                        "لم تُرصد أي إشارات شذوذ (Z-score أو Isolation Forest) لهذه السلعة في النطاق الزمني المحدد.",
                    )
                )

st.info(
    t(
        "**Use alerts as a review queue, not a conclusion.** A large or unusual price movement can reflect data-quality issues, "
        "seasonality, unit shifts, supply conditions, or macroeconomic shocks. Verify source records before escalation.",
        "**استخدم التنبيهات كقائمة للمراجعة لا كحكم نهائي.** قد يعكس التحرك المفاجئ الموسمية، تغيرات العرض، أو صدمات اقتصادية؛ تحقّق دائماً من السياق قبل اتخاذ القرار.",
    ),
    icon=":material/info:",
)

with st.expander(t("How reliable are the risk levels?", "ما مدى موثوقية مستويات الخطر؟")):
    validation = config.get("risk_validation_test_periods", {})
    if validation:
        thresholds = config.get("surge_threshold_pct", {})
        st.markdown(
            t(
                f"Tested on out-of-calibration periods (2023-06 to 2026-05). A **surge** means a price rise of "
                f"{thresholds.get('Veg', 10):.0f}% or more for Vegetables & Fruits and {thresholds.get('Other', 5):.0f}% or more for other items, one month later.",
                f"تم الاختبار على فترات غير مستخدمة في المعايرة (يونيو 2023 – مايو 2026). تعني **القفزة السعرية** ارتفاعاً بنسبة {thresholds.get('Veg', 10):.0f}% فأكثر للخضر والفاكهة و{thresholds.get('Other', 5):.0f}% فأكثر لباقي السلع في الشهر التالي.",
            )
        )
        lvl_col = t("Risk level", "مستوى الخطر")
        fc_col = t("Forecasts", "عدد التوقعات")
        sg_col = t("Surges that followed", "القفزات التي تبعته")
        rt_col = t("Surge rate (%)", "معدل تحقق القفزة (%)")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        lvl_col: RISK_AR.get(lvl, lvl) if ar else lvl,
                        fc_col: v["rows"],
                        sg_col: v["surges"],
                        rt_col: v["surge_rate"] * 100,
                    }
                    for lvl, v in validation.items()
                ]
            ),
            hide_index=True,
            width="stretch",
            column_config={rt_col: st.column_config.NumberColumn(format="%.1f%%")},
        )
        st.caption(t("Surges are rare outside Vegetables & Fruits, and most occurred in 2023–2024.", "القفزات السعرية نادرة خارج فئة الخضر والفاكهة، ومعظمها حدث خلال 2023–2024."))
    else:
        st.info(t("Validation summary is currently unavailable.", "ملخص التحقق غير متاح حالياً."))

with st.expander(t("Methodology & Alert Rules", "منهجية التنبيهات وقواعد المخاطر")):
    if ar:
        st.markdown(
            """
            - **منظومة المخاطر الآلية:** تجمع بين الاختبار التاريخي خارج العينة وأحدث توقع شهري، وتُحدَّث تلقائياً كل شهر مع ورود بيانات جديدة.
            - **مستوى الخطر:** يرتّب توقع الشهر التالي لكل سلعة مقارنةً بالتوقعات التاريخية (**أعلى 10% = خطر مرتفع**، **الـ 20% التالية = خطر متوسط**)، بحدود منفصلة للخضر والفاكهة.
            - **التغير غير المعتاد (|Z-score| ≥ 2):** ينبه عند انحراف تغير الشهر الحالي بمقدار انحرافين معياريين على الأقل عن متوسط الـ 12 شهراً السابقة (مع حد أدنى 1 نقطة مئوية لتجنب الإنذارات الكاذبة).
            - **النمط الغريب (Isolation Forest):** إشارة ثانوية ترصد التركيبات غير المألوفة بين التغير الشهري، معامل Z، والتذبذب (أعلى 5%).
            """
        )
    else:
        st.markdown(
            """
            - **Automated Risk Pipeline:** Combines historical out-of-sample backtests with the latest live next-month forecast, updated automatically every month when new market data arrive.
            - **Risk Level:** Ranks each commodity's predicted next-month price increase against past out-of-sample forecasts (**top 10% = High risk**, **next 20% = Medium risk**), using separate cutoffs for *Vegetables & Fruits* and other food groups.
            - **Unusual Change (|Z-score| ≥ 2):** Flags when a commodity's monthly price change deviates by at least 2 standard deviations from its previous 12-month average (with a 1-percentage-point floor on standard deviation to avoid false alarms on stable items).
            - **Strange Pattern (Isolation Forest):** Secondary multivariate anomaly signal flagging unusual combinations of recent price change, Z-score, and 6-month volatility (top 5% threshold).
            """
        )

footer(t("FoodWise Egypt • Food Price Intelligence Platform", "فود وايز مصر • منصة ذكاء أسعار الغذاء"))
