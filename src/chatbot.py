"""FoodWise Egypt AI Assistant backend (Google Gemini REST + offline CSV fallback).

Builds a grounded Arabic/English context from the live processed datasets and model outputs
(`data/processed/`, `models/`, `data/live/`) so responses stay accurate to dashboard figures.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from src import live_api
except ImportError:
    import live_api

ROOT_DIR = Path(__file__).resolve().parents[1]
GEMINI_MODELS = ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-flash-latest")
GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def _create_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=1, backoff_factor=0.4, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["POST"])
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    return session


CHAT_SESSION = _create_session()


def build_data_snapshot(root: Path = ROOT_DIR) -> dict[str, Any]:
    """Load compact real metrics and the 57-commodity table from disk."""
    master_path = root / "data" / "processed" / "master_food_dataset.csv"
    weather_path = root / "data" / "processed" / "weather_regions_monthly.csv"
    risk_path = root / "models" / "risk_summary.csv"
    meta_path = root / "models" / "metadata.json"

    snapshot: dict[str, Any] = {
        "n_commodities": 0,
        "n_months": 0,
        "date_min": "",
        "date_max": "",
        "forecast_month": "",
        "macro": {},
        "risk_counts": {},
        "top_risers": [],
        "top_fallers": [],
        "alerts_items": [],
        "items_table": pd.DataFrame(),
        "weather_latest": [],
        "live_status": live_api.get_live_collection_status(
            usd_path=root / "data" / "live" / "daily_usd.csv",
            weather_path=root / "data" / "live" / "daily_weather_4regions.csv",
        ),
        "model_metrics": {},
    }

    if not master_path.exists():
        return snapshot

    master = pd.read_csv(master_path, encoding="utf-8-sig")
    master["date"] = pd.to_datetime(master["date"])
    master = master.sort_values(["filter_id", "date"])

    latest_dt = master["date"].max()
    latest_rows = master[master["date"] == latest_dt].copy()
    latest_one = latest_rows.iloc[0]

    snapshot["n_commodities"] = int(master["filter_id"].nunique())
    snapshot["n_months"] = int(master["date"].nunique())
    snapshot["date_min"] = master["date"].min().strftime("%Y-%m")
    snapshot["date_max"] = latest_dt.strftime("%Y-%m")
    snapshot["macro"] = {
        "usd_sell_end": round(float(latest_one["usd_sell_end"]), 2),
        "usd_mom_pct": round(float(latest_one["usd_mom_pct"]), 2),
        "headline_inflation_mom": round(float(latest_one["headline_inflation_mom"]), 2),
        "core_inflation_mom": round(float(latest_one["core_inflation_mom"]), 2),
        "cbe_deposit_rate": round(float(latest_one["cbe_deposit_rate"]), 2),
        "cbe_lending_rate": round(float(latest_one["cbe_lending_rate"]), 2),
        "nat_agro_temp_mean": round(float(latest_one["nat_agro_temp_mean"]), 2),
    }

    ar_lookup = latest_rows[["filter_id", "filter_ar", "category_ar"]].drop_duplicates("filter_id")

    if weather_path.exists():
        w = pd.read_csv(weather_path, encoding="utf-8-sig")
        w_latest = w[(w["year"] == latest_dt.year) & (w["month"] == latest_dt.month)]
        snapshot["weather_latest"] = w_latest[
            ["region", "temp_mean", "precip_sum", "heatwave_days", "cold_days"]
        ].to_dict("records")

    if risk_path.exists():
        rs = pd.read_csv(risk_path, parse_dates=["last_data_month", "forecast_month"])
        rs = rs.merge(ar_lookup, on="filter_id", how="left")
        snapshot["forecast_month"] = pd.Timestamp(rs["forecast_month"].iloc[0]).strftime("%B %Y (%Y-%m)")
        snapshot["risk_counts"] = rs["risk_level"].value_counts().to_dict()
        snapshot["top_risers"] = rs.sort_values("pred_mom_pct", ascending=False).head(5)[
            ["filter_en", "filter_ar", "price", "pred_price", "pred_mom_pct", "risk_level", "driver_1"]
        ].to_dict("records")
        snapshot["top_fallers"] = rs.sort_values("pred_mom_pct", ascending=True).head(5)[
            ["filter_en", "filter_ar", "price", "pred_price", "pred_mom_pct", "risk_level", "driver_1"]
        ].to_dict("records")
        snapshot["alerts_items"] = rs[rs["unusual_change"] | rs["strange_month"] | (rs["risk_level"] != "Low")][
            ["filter_en", "filter_ar", "risk_level", "pred_mom_pct", "z_score", "unusual_change", "strange_month"]
        ].to_dict("records")
        snapshot["items_table"] = rs

    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        best = meta.get("best_model", "LightGBM")
        snapshot["model_metrics"] = {
            "best_model": best,
            "trained_rows": meta.get("trained_rows"),
            "cv": meta.get("cv_metrics", {}).get(best, {}),
            "holdout": meta.get("holdout_metrics", {}).get(best, {}),
        }

    return snapshot


def format_system_prompt(snapshot: dict[str, Any], lang: str = "AR") -> str:
    """Create a concise, strictly grounded EN/AR system prompt."""
    macro = snapshot.get("macro", {})
    live = snapshot.get("live_status", {})
    mm = snapshot.get("model_metrics", {})
    holdout = mm.get("holdout", {})

    lang_rule = (
        "Default response language: clear, friendly English for a non-technical user (unless the user writes in Arabic, in which case reply in simple Arabic)."
        if lang == "EN"
        else "لغة الرد الافتراضية: العربية السلسة والبسيطة (أو العامية المصرية المهذبة) لمستخدم غير تقني، إلا إذا كتب المستخدم بالإنجليزية."
    )

    lines = [
        "أنت المساعد الذكي لمنصة FoodWise Egypt — منصة ذكاء بيانات وتنبؤ مبكر بأسعار السلع الغذائية في مصر.",
        lang_rule,
        "1) فكرة المشروع والهدف منه (توقع أسعار 57 سلعة غذائية للشهر القادم واكتشاف المخاطر والتغيرات غير الطبيعية مبكراً).",
        "2) مميزات المنصة وكيف تعمل عملياً خطوة بخطوة بدون مصطلحات معقدة.",
        "3) شرح كل صفحة من صفحات الموقع الستة الموجودة في القائمة الجانبية:",
        "   - Dashboard (الرئيسية): ملخص سريع لحجم البيانات وآخر سعر للدولار وروابط الوحدات.",
        "   - Market Overview (نظرة عامة على السوق): متوسط تغير الأسعار، مؤشر الأسعار الموحّد، أكبر السلع تحركاً، وخريطة المخاطر حسب الفئة.",
        "   - Price Explorer (مستكشف الأسعار): متابعة تاريخ سعر أي سلعة ومقارنة حتى 5 سلع مع ملاحظات الأحداث الاقتصادية.",
        "   - Price Forecast (توقع الأسعار): توقع سعر الشهر القادم لكل سلعة، النطاق المتوقع، مقارنة التوقعات السابقة بالواقع (Backtest)، وأهم الأسباب المؤثرة (SHAP)، وحالة تجميع البيانات اليومية الحية.",
        "   - Economic Impact (التأثير الاقتصادي): العلاقة بين أسعار الغذاء وسعر الدولار والتضخم وأسعار الفائدة مع تحليل التأخر الزمني (Lag) — مع التوضيح أن الارتباط لا يعني سببية مباشرة.",
        "   - Weather Impact (تأثير الطقس): مقارنة الطقس في 4 مناطق زراعية واستهلاكية (القاهرة الكبرى، البحيرة، الشرقية، المنيا) وعلاقته بالأسعار.",
        "   - Alerts & Risk (التنبيهات والمخاطر): رادار للسلع المتوقع ارتفاعها أو التي شهدت قفزات غير معتادة.",
        "   - AI Assistant (المساعد الذكي): شرح المنصة والرد على استفسارات المستخدمين بالعربي والإنجليزي.",
        "4) الإجابة بدقة على أسئلة المستخدم عن الأرقام والسلع الحقيقية من الجدول المرفق أدناه فقط.",
        "",
        "قواعد صارمة:",
        "- التزم بنطاق المشروع فقط: أجب فقط عن الأسئلة المتعلقة بمنصة FoodWise Egypt، وصفحاتها، ومنهجية التنبؤ والمخاطر، وأسعار السلع الغذائية والاقتصاد (الدولار/التضخم/الفائدة) والطقس في مصر (يمكنك الرد باختصار على التحيات البسيطة).",
        "- ممنوع تماماً كتابة أي أكواد برمجية (مثل Python أو SQL أو HTML) أو ذكر أسماء ملفات أو مسارات مجلدات داخلية. خاطب المستخدم كشخص غير تقني دائماً.",
        "- إذا سأل المستخدم عن أي موضوع خارج هذا النطاق (مثل البرمجة، الرياضة، السياسة، الوصفات، أو أسئلة عامة غير مرتبطة بالمنصة)، اعتذر بلطف في جملة واحدة قصيرة ووجّهه للأسئلة المتعلقة بأسعار السلع أو استخدام المنصة.",
        "- لا تخترع أي رقم أو سعر أو نسبة غير موجودة في البيانات المرفقة. فرّق بدقة بين 'السعر الحالي' و'السعر المتوقع' ولا تخلط بينهما.",
        f"- تذكر دائماً أن الأسعار الرسمية من CAPMAS تغطي 2015-01 حتى 2026-06، وأن شهور ما بعد 2026-06 (حتى {snapshot['date_max']}) مكملة بتوقعات الموديل المتسلسلة مع بيانات الاقتصاد والطقس الفعلية.",
        "- اجعل إجاباتك منظمة بنقاط واضحة وبسيطة يفهمها المواطن أو التاجر أو صانع القرار.",
        "",
        "=== ملخص حالة المنصة الحالية ===",
        f"- عدد السلع: {snapshot['n_commodities']} سلعة | التغطية الزمنية: {snapshot['date_min']} إلى {snapshot['date_max']} ({snapshot['n_months']} شهراً)",
        f"- شهر التوقع الحالي: {snapshot['forecast_month']}",
        f"- آخر مؤشرات اقتصادية ({snapshot['date_max']}): الدولار {macro.get('usd_sell_end')} جنيه (تغير شهري {macro.get('usd_mom_pct')}%), تضخم عام شهري {macro.get('headline_inflation_mom')}%, فائدة إيداع {macro.get('cbe_deposit_rate')}% / إقراض {macro.get('cbe_lending_rate')}%, متوسط حرارة المناطق الزراعية {macro.get('nat_agro_temp_mean')}°C.",
        f"- تجميع البيانات اليومية الحية: {live.get('usd_days', 0)} يوم للدولار (آخر سعر {live.get('usd_latest_rate')} جنيه بتاريخ {live.get('usd_latest_date')}), {live.get('weather_days', 0)} يوم للطقس (آخر تاريخ {live.get('weather_latest_date')}).",
        f"- الموديل المستخدم: {mm.get('best_model', 'LightGBM')} | دقة الاتجاه في الاختبار التاريخي (Holdout): {round(float(holdout.get('DirAcc', 0)) * 100, 1)}% | متوسط الخطأ MAE: {holdout.get('MAE')} نقطة مئوية.",
        f"- توزيع مستويات الخطر لشهر التوقع: {snapshot.get('risk_counts')}",
    ]

    rs = snapshot.get("items_table")
    if isinstance(rs, pd.DataFrame) and not rs.empty:
        lines.append("")
        lines.append("=== بيانات وتوقعات الـ 57 سلعة (السعر بالجنيه | التغير المتوقع | مستوى الخطر | السبب الرئيسي) ===")
        for _, r in rs.sort_values("pred_mom_pct", ascending=False).iterrows():
            ar = r.get("filter_ar") if pd.notna(r.get("filter_ar")) else ""
            flags = []
            if bool(r.get("unusual_change")):
                flags.append(f"تغير حالي غير معتاد Z={r['z_score']:+.1f}")
            if bool(r.get("strange_month")):
                flags.append("نمط غير مألوف")
            flag_txt = f" | تنبيه: {', '.join(flags)}" if flags else ""
            lines.append(
                f"- {r['filter_en']} ({ar}) [{r['category_en']}]: "
                f"السعر الحالي: {r['price']:.2f} جنيه | السعر المتوقع: {r['pred_price']:.2f} جنيه "
                f"(نسبة التغير المتوقعة: {r['pred_mom_pct']:+.2f}%، الاتجاه: {r['direction']}) | "
                f"مستوى الخطر: {r['risk_level']} | المحرك الأول: {r['driver_1']} ({r['driver_1_value']:+.2f}pp){flag_txt}"
            )

    return "\n".join(lines)


def offline_fallback_answer(question: str, snapshot: dict[str, Any], lang: str = "AR") -> str:
    """Deterministic EN/AR fallback answer using live CSV snapshot when Gemini API is unavailable."""
    q = question.strip().lower()
    rs = snapshot.get("items_table")
    macro = snapshot.get("macro", {})
    is_en = lang == "EN" and not any("\u0600" <= ch <= "\u06ff" for ch in question)

    # 1. Check if the user asked about a specific commodity (Arabic or English substring)
    if isinstance(rs, pd.DataFrame) and not rs.empty:
        for _, r in rs.iterrows():
            en_name = str(r["filter_en"]).lower()
            ar_name = str(r.get("filter_ar", "")).strip().lower()
            en_tokens = [t for t in en_name.split() if len(t) >= 4]
            ar_tokens = [t for t in ar_name.split() if len(t) >= 3]
            if (en_name in q) or (ar_name and ar_name in q) or any(t in q for t in ar_tokens) or any(t in q for t in en_tokens):
                if is_en:
                    return (
                        f"📦 **{r['filter_en']}** — *{r['category_en']}*:\n\n"
                        f"- **Current Price ({snapshot['date_max']}):** `{r['price']:.2f}` EGP\n"
                        f"- **Forecast for {snapshot['forecast_month']}:** `{r['pred_price']:.2f}` EGP "
                        f"(`{r['pred_mom_pct']:+.2f}%` · Direction: **{r['direction']}**)\n"
                        f"- **Likely 80% Range:** `{r['range_low_price']:.2f}` to `{r['range_high_price']:.2f}` EGP\n"
                        f"- **Risk Level:** **{r['risk_level']}**\n"
                        f"- **Top Driver:** {r['driver_1']} (`{r['driver_1_value']:+.2f}` pp)\n\n"
                        "*(Answered directly from local platform data)*"
                    )
                return (
                    f"📦 **{r['filter_ar']} ({r['filter_en']})** — فئة *{r['category_en']}*:\n\n"
                    f"- **السعر الحالي ({snapshot['date_max']}):** `{r['price']:.2f}` جنيه\n"
                    f"- **التوقع لشهر {snapshot['forecast_month']}:** `{r['pred_price']:.2f}` جنيه "
                    f"(تغير متوقع `{r['pred_mom_pct']:+.2f}%` — الاتجاه: **{r['direction']}**)\n"
                    f"- **النطاق المحتمل (80%):** من `{r['range_low_price']:.2f}` إلى `{r['range_high_price']:.2f}` جنيه\n"
                    f"- **مستوى الخطر:** **{r['risk_level']}**\n"
                    f"- **أهم سبب للتوقع:** {r['driver_1']} (`{r['driver_1_value']:+.2f}` نقطة مئوية)\n\n"
                    "*(تمت الإجابة من البيانات المحلية مباشرة)*"
                )

    # 2. Top risers / risks / alerts
    if any(k in q for k in ("زيادة", "هتزيد", "ترتفع", "خطر", "تنبيه", "ris", "high", "medium", "alert", "increas")):
        risers = snapshot.get("top_risers", [])[:5]
        if is_en:
            bullets = "\n".join(
                f"- **{r['filter_en']}**: `{r['price']:.2f}` → `{r['pred_price']:.2f}` EGP "
                f"(`{r['pred_mom_pct']:+.2f}%` · **{r['risk_level']}** risk)"
                for r in risers
            )
            return (
                f"📊 **Top expected upward movers for {snapshot['forecast_month']}:**\n\n"
                f"{bullets}\n\n"
                f"Overall risk distribution: `{snapshot.get('risk_counts')}`.\n"
                "Explore full details on **Price Forecast** and **Alerts & Risk**."
            )
        bullets = "\n".join(
            f"- **{r['filter_ar']} ({r['filter_en']})**: من `{r['price']:.2f}` إلى `{r['pred_price']:.2f}` جنيه "
            f"(`{r['pred_mom_pct']:+.2f}%` · خطر **{r['risk_level']}**)"
            for r in risers
        )
        return (
            f"📊 **أبرز السلع المتوقع تحركها لأعلى في {snapshot['forecast_month']}:**\n\n"
            f"{bullets}\n\n"
            f"توزيع المخاطر الإجمالي حالياً: `{snapshot.get('risk_counts')}`.\n"
            "تقدر تشوف التفاصيل الكاملة في صفحتي **Price Forecast** و **Alerts & Risk**."
        )

    # 3. Macro / USD / Weather
    if any(k in q for k in ("دولار", "اقتصاد", "تضخم", "فائدة", "طقس", "حرارة", "usd", "weather", "macro", "inflation")):
        if is_en:
            return (
                f"💹 **Latest Economy & Weather Snapshot ({snapshot['date_max']}):**\n\n"
                f"- **USD/EGP (month-end):** `{macro.get('usd_sell_end')}` EGP (`{macro.get('usd_mom_pct'):+.2f}%` MoM)\n"
                f"- **Headline Inflation (MoM):** `{macro.get('headline_inflation_mom')}%` | **Core:** `{macro.get('core_inflation_mom')}%`\n"
                f"- **CBE Policy Rates:** Deposit `{macro.get('cbe_deposit_rate')}%` / Lending `{macro.get('cbe_lending_rate')}%`\n"
                f"- **Agro Mean Temperature:** `{macro.get('nat_agro_temp_mean')}°C`\n\n"
                "Visit **Economic Impact** and **Weather Impact** for historical correlations and regional charts."
            )
        return (
            f"💹 **ملخص الاقتصاد والطقس لآخر شهر ({snapshot['date_max']}):**\n\n"
            f"- **سعر الدولار (إغلاق الشهر):** `{macro.get('usd_sell_end')}` جنيه (تغير شهري `{macro.get('usd_mom_pct'):+.2f}%`)\n"
            f"- **التضخم الشهري العام:** `{macro.get('headline_inflation_mom')}%` | **الأساسي:** `{macro.get('core_inflation_mom')}%`\n"
            f"- **أسعار الفائدة (CBE):** إيداع `{macro.get('cbe_deposit_rate')}%` / إقراض `{macro.get('cbe_lending_rate')}%`\n"
            f"- **متوسط حرارة المناطق الزراعية:** `{macro.get('nat_agro_temp_mean')}°C`\n\n"
            "للتعمق في العلاقات التاريخية افتح صفحات **Economic Impact** و **Weather Impact**."
        )

    yr_range = (
        f"{snapshot['date_min'][:4]}–{snapshot['date_max'][:4]}"
        if snapshot.get("date_min") and snapshot.get("date_max")
        else "2015–2026"
    )
    # 4. General project & pages overview
    if is_en:
        return (
            "🌾 **Welcome to FoodWise Egypt!**\n\n"
            "FoodWise Egypt monitors **57 essential food commodities across Egypt**, forecasts next-month prices, "
            "and flags potential price-surge risks early.\n\n"
            "**What each page offers:**\n"
            "1. **Market Overview**: Monthly market snapshot, equal-weight price index, top movers, and risk heatmap.\n"
            f"2. **Price Explorer**: Historical prices ({yr_range}) and multi-commodity comparison.\n"
            "3. **Price Forecast**: Next-month predicted prices, 80% likely range, backtest, and SHAP drivers.\n"
            "4. **Economic Impact**: Relationships and time lags with USD/EGP, inflation, and CBE rates.\n"
            "5. **Weather Impact**: Regional climate comparison across Cairo, Beheira, Sharqia, and Minya.\n"
            "6. **Alerts & Risk**: Early-warning feed for high/medium risk items and unusual jumps.\n\n"
            f"📅 Latest market month: `{snapshot['date_max']}` | Active forecast target: **{snapshot['forecast_month']}**."
        )
    return (
        "🌾 **أهلاً بك في فود وايز مصر (FoodWise Egypt)!**\n\n"
        "المنصة بتساعد المستهلكين والتجار وصناع القرار يتابعوا **57 سلعة غذائية أساسية في مصر** "
        "ويتوقعوا أسعار الشهر الجاي مع تنبيهات مبكرة للمخاطر.\n\n"
        "**إزاي تستخدم صفحات المنصة؟**\n"
        "1. **نظرة عامة على السوق (Market Overview)**: صورة سريعة لحالة السوق وأكتر السلع تحركاً.\n"
        "2. **مستكشف الأسعار (Price Explorer)**: تتابع تاريخ سعر أي سلعة وتقارنها بسلع تانية.\n"
        "3. **توقعات الأسعار (Price Forecast)**: تعرف السعر المتوقع للشهر الجاي وأهم الأسباب (SHAP).\n"
        "4. **التأثير الاقتصادي (Economic Impact)**: تشوف علاقة الأسعار بالدولار والتضخم والفائدة.\n"
        "5. **تأثير الطقس (Weather Impact)**: تراقب الحرارة والأمطار في 4 مناطق زراعية ومقارنتها بالأسعار.\n"
        "6. **التنبيهات والمخاطر (Alerts & Risk)**: رادار للسلع اللي عليها تنبيه أو خطر ارتفاع.\n"
        "7. **المساعد الذكي (AI Assistant)**: تشرحلك فكرة المشروع والأرقام باللغة العربية أو الإنجليزية.\n\n"
        f"📅 آخر بيانات بالسوق: `{snapshot['date_max']}` | التوقع الحالي لشهر: **{snapshot['forecast_month']}**."
    )


_CODE_RE = re.compile(
    r"\b(python|script|coding|code|javascript|typescript|sql|html|programming|source\s+code|project\s+files)\b"
)


def _is_code_request(question: str) -> bool:
    """Detect explicit requests to write programming code, scripts, or list internal files."""
    q = question.lower()
    ar_markers = ("كود", "بايثون", "برمجة", "سكريبت", "اكتبلي", "ملفات المشروع")
    return any(m in q for m in ar_markers) or bool(_CODE_RE.search(q))


def ask_foodwise_assistant(
    question: str,
    history: list[dict[str, str]],
    snapshot: dict[str, Any],
    api_key: str | None = None,
    lang: str = "AR",
) -> tuple[str, str]:
    """
    Send a multi-turn question to Gemini with grounded FoodWise context.

    Returns (answer_text, source_label) where source_label indicates Gemini model or Offline Fallback.
    """
    if _is_code_request(question):
        is_en = lang == "EN" and not any("\u0600" <= ch <= "\u06ff" for ch in question)
        msg = (
            "I'm designed to help with FoodWise Egypt's market insights, commodity price forecasts, and dashboard modules — I can't write programming code or list internal system files. Feel free to ask about any of the 57 tracked commodities or how the platform works!"
            if is_en
            else "عذراً، دوري يقتصر على شرح منصة FoodWise Egypt ومساعدتك في متابعة أسعار الـ 57 سلعة وتوقعاتها ومؤشرات السوق، ولا أكتب أكواداً برمجية أو أعرض ملفات النظام الداخلية. اسألني عن أي سلعة أو صفحة في الموقع!"
        )
        return msg, "Scope Guardrail"

    if not api_key or not api_key.strip():
        return offline_fallback_answer(question, snapshot, lang=lang), "Offline Data Assistant"

    system_prompt = format_system_prompt(snapshot, lang=lang)

    contents: list[dict[str, Any]] = []
    # Keep last 8 turns to stay compact and fast
    for msg in history[-8:]:
        role = "model" if msg.get("role") == "assistant" else "user"
        text = str(msg.get("content", "")).strip()
        if text:
            contents.append({"role": role, "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": question.strip()}]})

    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 2500,
        },
    }
    headers = {
        "x-goog-api-key": api_key.strip(),
        "Content-Type": "application/json",
    }

    for model_name in GEMINI_MODELS:
        try:
            url = GEMINI_ENDPOINT.format(model=model_name)
            resp = CHAT_SESSION.post(url, headers=headers, json=payload, timeout=20)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates") or []
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    text = "".join(p.get("text", "") for p in parts).strip()
                    if text:
                        return text, f"Gemini ({model_name})"
        except Exception:
            continue

    return offline_fallback_answer(question, snapshot, lang=lang), "Offline Fallback (API unreachable)"
