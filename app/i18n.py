"""Bilingual (EN / AR RTL) localization helpers for FoodWise Egypt."""
from __future__ import annotations

import pandas as pd
import streamlit as st

LANG_OPTIONS = ["EN", "AR"]
LANG_LABELS = {"EN": "English", "AR": "العربية"}

CATEGORY_AR = {
    "Vegetables & Fruits": "خضر وفاكهة",
    "Grains & Legumes": "حبوب وبقول",
    "Oils & Fats": "زيوت ودهون",
    "Poultry & Eggs": "دواجن وبيض",
    "Red Meats": "لحوم حمراء",
    "Fish & Seafood": "أسماك ومأكولات بحرية",
    "Milk & Dairy": "ألبان ومنتجاتها",
    "Groceries & Spices": "بقالة وعطارة",
}

RISK_AR = {"High": "مرتفع", "Medium": "متوسط", "Low": "منخفض"}
DIRECTION_AR = {"Up": "صعود", "Down": "هبوط", "Stable": "مستقر"}
DRIVER_AR = {
    "Seasonality": "الموسمية",
    "Recent price trend": "اتجاه السعر الأخير",
    "Item identity": "طبيعة السلعة",
    "Weather": "الطقس",
    "Inflation": "التضخم",
    "Exchange rate": "سعر الصرف",
}

REGION_LABELS_AR = {
    "Greater_Cairo": "القاهرة الكبرى",
    "West_Delta_Beheira": "البحيرة (غرب الدلتا)",
    "East_Delta_Sharqia": "الشرقية (شرق الدلتا)",
    "Upper_Egypt_Minya": "المنيا (صعيد مصر)",
}

MONTHS_AR = {
    1: "يناير", 2: "فبراير", 3: "مارس", 4: "أبريل",
    5: "مايو", 6: "يونيو", 7: "يوليو", 8: "أغسطس",
    9: "سبتمبر", 10: "أكتوبر", 11: "نوفمبر", 12: "ديسمبر",
}


def get_lang() -> str:
    """Return active UI language ('EN' or 'AR'). Defaults to Arabic ('AR')."""
    if "fw_lang" not in st.session_state or st.session_state["fw_lang"] not in LANG_OPTIONS:
        st.session_state["fw_lang"] = "AR"
    return st.session_state["fw_lang"]


def is_ar() -> bool:
    return get_lang() == "AR"


def t(en: str, ar: str) -> str:
    """Select English or Arabic string based on active language."""
    return ar if is_ar() else en


def fmt_month(dt: pd.Timestamp, short: bool = False) -> str:
    """Format a Timestamp as 'December 2026' / 'ديسمبر 2026' (or short English)."""
    ts = pd.Timestamp(dt)
    if is_ar():
        return f"{MONTHS_AR[int(ts.month)]} {ts.year}"
    return ts.strftime("%b %Y" if short else "%B %Y")


def build_item_ar_map(master_df: pd.DataFrame) -> dict[str, str]:
    """Map English commodity names (`filter_en`) to Arabic (`filter_ar`)."""
    if master_df.empty or "filter_ar" not in master_df.columns:
        return {}
    pairs = master_df[["filter_en", "filter_ar"]].dropna().drop_duplicates("filter_en")
    return dict(zip(pairs["filter_en"], pairs["filter_ar"]))


def item_label(name_en: str, ar_map: dict[str, str]) -> str:
    """Return localized display label for a commodity."""
    if is_ar():
        return ar_map.get(name_en, name_en)
    return name_en


def cat_label(cat_en: str) -> str:
    """Return localized display label for a food category."""
    if is_ar():
        return CATEGORY_AR.get(cat_en, cat_en)
    return cat_en


def localize_ar_explanation(fc: pd.Series) -> str:
    """Build a natural Arabic explanation sentence from precomputed SHAP driver columns."""
    pct = float(fc["pred_mom_pct"])
    d1 = DRIVER_AR.get(str(fc["driver_1"]), str(fc["driver_1"]))
    d2 = DRIVER_AR.get(str(fc["driver_2"]), str(fc["driver_2"]))
    d3 = DRIVER_AR.get(str(fc["driver_3"]), str(fc["driver_3"]))
    v1, v2, v3 = float(fc["driver_1_value"]), float(fc["driver_2_value"]), float(fc["driver_3_value"])
    return (
        f"التغير المتوقع {pct:+.1f}%. أبرز العوامل المؤثرة: "
        f"{d1} ({v1:+.1f} نقطة)، {d2} ({v2:+.1f} نقطة)، و{d3} ({v3:+.1f} نقطة)."
    )
