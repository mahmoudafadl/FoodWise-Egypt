from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from i18n import fmt_month, is_ar, t
from sidebar import render_sidebar
from src import live_api
from theme import (
    INK,
    INK_2,
    LIME,
    LIME_SOFT,
    ORANGE,
    ORANGE_SOFT,
    WHITE,
    apply_theme,
    footer,
    hero,
    kpi,
)
from utils import load_master_data

st.set_page_config(
    page_title=t("FoodWise Egypt | Food Price Intelligence", "فود وايز مصر | منصة ذكاء أسعار الغذاء"),
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

CARD_CSS = """
<style>
.m-top { display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 2.2rem; }
.m-badge { width: 56px; height: 56px; border-radius: 18px; display: flex; align-items: center; justify-content: center; font-size: 1.8rem; }
.m-num { font-size: .95rem; font-weight: 700; opacity: .45; }
.m-title { font-size: 1.4rem; font-weight: 800; letter-spacing: -.3px; margin: 0 0 .4rem 0; }
.m-desc { font-size: .95rem; opacity: .75; min-height: 3.2rem; line-height: 1.6; margin-bottom: 1.2rem; }

[class*="st-key-card_"] {
    position: relative; overflow: hidden;
    min-height: 300px; justify-content: space-between;
    background: #FFFFFF;
    border: 1px solid #E3E3E3;
    border-radius: 28px; padding: 1.7rem 1.5rem 1.5rem 1.5rem;
    transition: transform .25s ease, background .25s ease,
                border-color .25s ease, box-shadow .25s ease;
}
[class*="st-key-card_"]::before {
    content: ""; position: absolute; left: 0; top: 0;
    width: 100%; height: 6px;
    background: linear-gradient(90deg, #D4F25E, #FF5A1F);
}
[class*="st-key-card_"] > * { position: relative; z-index: 1; }

[class*="st-key-card_"] .m-badge { background: #E9F7A5; transition: background .25s ease; }
[class*="st-key-card_"] .m-title { color: #141414 !important; transition: color .25s ease; }
[class*="st-key-card_"] .m-desc  { color: #141414 !important; opacity: .62; transition: color .25s ease; }
[class*="st-key-card_"] .m-num   { color: #FF5A1F !important; opacity: 1; }

[class*="st-key-card_"] a[data-testid="stPageLink-NavLink"] {
    background: #141414; border-radius: 16px; padding: .7rem 1.1rem;
    justify-content: space-between; transition: background .25s ease;
}
[class*="st-key-card_"] a[data-testid="stPageLink-NavLink"] * {
    color: #fff !important; font-weight: 700;
}
[class*="st-key-card_"] a[data-testid="stPageLink-NavLink"]::after {
    content: "→"; color: #D4F25E; font-weight: 800; font-size: 1.1rem;
}

[class*="st-key-card_"]:hover {
    transform: translateY(-6px);
    background: #141414; border-color: #141414;
    box-shadow: 0 18px 36px rgba(20,20,20,.25);
}
[class*="st-key-card_"]:hover .m-badge { background: #D4F25E; }
[class*="st-key-card_"]:hover .m-title { color: #fff !important; }
[class*="st-key-card_"]:hover .m-desc  { color: #fff !important; opacity: .7; }
[class*="st-key-card_"]:hover a[data-testid="stPageLink-NavLink"] { background: #D4F25E; }
[class*="st-key-card_"]:hover a[data-testid="stPageLink-NavLink"] * { color: #141414 !important; }
[class*="st-key-card_"]:hover a[data-testid="stPageLink-NavLink"]::after { color: #141414; }

.st-key-fw_card_ai_cta {
    background: linear-gradient(120deg, #141414 0%, #232818 60%, #2D1B14 100%) !important;
    border: 1.5px solid #D4F25E !important;
}
.st-key-fw_card_ai_cta .m-title { color: #FFFFFF !important; }
.st-key-fw_card_ai_cta .m-desc { color: rgba(255,255,255,0.78) !important; opacity: 1 !important; min-height: 0; margin-bottom: 0; }
.st-key-fw_card_ai_cta a[data-testid="stPageLink-NavLink"] {
    background: #D4F25E !important; border-radius: 999px !important; padding: .65rem 1.1rem !important;
}
.st-key-fw_card_ai_cta a[data-testid="stPageLink-NavLink"] * { color: #141414 !important; font-weight: 800 !important; }
.st-key-fw_card_ai_cta a[data-testid="stPageLink-NavLink"]:hover { background: #FF5A1F !important; }
.st-key-fw_card_ai_cta a[data-testid="stPageLink-NavLink"]:hover * { color: #FFFFFF !important; }

@media (max-width: 768px) {
    .st-key-fw_card_ai_cta [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        align-items: stretch !important;
        gap: 0.9rem !important;
    }
    .st-key-fw_card_ai_cta [data-testid="stColumn"] {
        width: 100% !important;
        flex: none !important;
    }
    .st-key-fw_card_ai_cta [data-testid="stMarkdownContainer"] {
        margin-bottom: 0 !important;
    }
    .st-key-fw_card_ai_cta .m-desc {
        margin-bottom: 0.25rem !important;
    }
    .st-key-fw_card_ai_cta a[data-testid="stPageLink-NavLink"] {
        margin-top: 0.45rem !important;
    }
}
@media (max-width: 640px) {
    .m-top { margin-bottom: 0.85rem; }
    .m-badge { width: 44px; height: 44px; border-radius: 14px; font-size: 1.4rem; }
    .m-title { font-size: 1.15rem; }
    .m-desc { font-size: 0.86rem; min-height: 0; margin-bottom: 0.8rem; }
    [class*="st-key-card_"] {
        min-height: 0;
        border-radius: 20px;
        padding: 1.05rem 1rem;
    }
    [class*="st-key-card_"] a[data-testid="stPageLink-NavLink"] {
        padding: 0.55rem 0.9rem;
        border-radius: 12px;
    }
}
</style>
"""

render_sidebar()
apply_theme(extra_css=CARD_CSS)
ar = is_ar()

modules = [
    dict(
        icon="📊",
        title=t("Market Overview", "نظرة عامة على السوق"),
        desc=t(
            "Get a comprehensive overview of food market performance.",
            "احصل على صورة شاملة لأداء سوق الغذاء وحركة الأسعار والمخاطر.",
        ),
        page="pages/1_Market_Overview.py",
        label=t("Explore Market Overview", "استكشف نظرة السوق"),
    ),
    dict(
        icon="📈",
        title=t("Price Explorer", "مستكشف الأسعار"),
        desc=t(
            "Analyze historical prices and compare commodities.",
            "حلّل الأسعار التاريخية وقارن بين السلع الغذائية عبر الزمن.",
        ),
        page="pages/2_Price_Explorer.py",
        label=t("Explore Price Trends", "استكشف اتجاهات الأسعار"),
    ),
    dict(
        icon="🔮",
        title=t("Price Forecasting", "توقعات الأسعار"),
        desc=t(
            "Explore predicted food prices and future trends.",
            "اطّلع على أسعار الشهر القادم المتوقعة وأهم العوامل المؤثرة.",
        ),
        page="pages/3_Price_Forecast.py",
        label=t("View Forecasts", "عرض التوقعات"),
    ),
    dict(
        icon="💹",
        title=t("Economic Impact", "التأثير الاقتصادي"),
        desc=t(
            "Understand how economic indicators influence food prices.",
            "افهم علاقة أسعار الغذاء بسعر الصرف والتضخم وأسعار الفائدة.",
        ),
        page="pages/4_Economic_Impact.py",
        label=t("Explore Economic Drivers", "استكشف المؤشرات الاقتصادية"),
    ),
    dict(
        icon="🌦️",
        title=t("Weather Impact", "تأثير الطقس"),
        desc=t(
            "Explore the relationship between climate conditions and food prices.",
            "تابع الظروف المناخية في 4 مناطق مصرية وعلاقتها بالأسعار.",
        ),
        page="pages/5_Weather_Impact.py",
        label=t("Explore Weather Impact", "استكشف تأثير الطقس"),
    ),
    dict(
        icon="⚠️",
        title=t("Alerts & Risk", "التنبيهات والمخاطر"),
        desc=t(
            "Identify unusual price movements and potential market risks.",
            "راقب التحركات غير المعتادة ومخاطر القفزات السعرية مبكراً.",
        ),
        page="pages/6_Alerts_and_Risk.py",
        label=t("View Risk Alerts", "عرض تنبيهات المخاطر"),
    ),
]

_EGYPT_FLAG_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="12" viewBox="0 0 18 12" '
    'style="border-radius:2px;box-shadow:0 0 0 1px rgba(20,20,20,0.14);flex-shrink:0;">'
    '<rect width="18" height="4" y="0" fill="#CE1126"/>'
    '<rect width="18" height="4" y="4" fill="#FFFFFF"/>'
    '<rect width="18" height="4" y="8" fill="#141414"/>'
    '<polygon points="9,4.6 8.35,6.8 9.65,6.8" fill="#C09300"/>'
    '</svg>'
)

hero(
    f'{_EGYPT_FLAG_SVG}<span>{t("Egypt Food Market Intelligence", "ذكاء سوق الغذاء المصري")}</span>',
    t("🌾 FoodWise <span>Egypt</span>", "🌾 فود وايز <span>مصر</span>"),
    t(
        "An integrated food price intelligence platform providing insights into "
        "market trends, price forecasts, economic drivers, and potential risks across Egypt.",
        "منصة متكاملة لمتابعة وتحليل وتوقع أسعار السلع الغذائية في مصر، وربطها بالمؤشرات الاقتصادية والطقس لاكتشاف المخاطر مبكراً.",
    ),
    large=True,
)

df = load_master_data()

if df.empty:
    st.warning(
        t(
            "Market dataset is not available yet. Please run the data preparation pipeline first.",
            "بيانات السوق غير متوفرة حالياً. يرجى التأكد من تشغيل منظومة تجهيز البيانات.",
        )
    )
else:
    df = df.sort_values("date")
    latest_row = df.iloc[-1]
    months = df["date"].dt.to_period("M").nunique()

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    kpi(
        c1,
        t("Tracked Commodities", "السلع المتابعة"),
        df["filter_id"].nunique(),
        t("Across all categories", "عبر جميع الفئات الغذائية"),
        INK,
    )
    kpi(
        c2,
        t("Timeline Coverage", "التغطية الزمنية"),
        t(f"{months} Months", f"{months} شهراً"),
        f"{df['date'].min().year} – {df['date'].max().year}",
        LIME,
    )
    kpi(
        c3,
        t("Latest Data Point", "أحدث شهر بالبيانات"),
        fmt_month(df["date"].max()),
        t("Most recent record", "أحدث سجل متاح"),
        INK_2,
    )
    cbe_usd = float(latest_row["usd_sell_end"])
    live_status = live_api.get_live_collection_status()
    fallback_usd = float(live_status["usd_latest_rate"]) if live_status.get("usd_latest_rate") else cbe_usd
    fallback_dt = live_status.get("usd_latest_date") or fmt_month(df["date"].max(), short=True)
    live_usd, usd_src = live_api.get_current_usd(fallback_usd)

    usd_sub = (
        t(
            f"Live today · {fmt_month(df['date'].max(), short=True)} CBE close: {cbe_usd:.2f}",
            f"تحديث اليوم لايف · إغلاق {fmt_month(df['date'].max())}: {cbe_usd:.2f}",
        )
        if usd_src == "Live API"
        else t(
            f"Latest log ({fallback_dt}) · {fmt_month(df['date'].max(), short=True)}: {cbe_usd:.2f}",
            f"أحدث سجل ({fallback_dt}) · إغلاق {fmt_month(df['date'].max())}: {cbe_usd:.2f}",
        )
    )
    kpi(
        c4,
        t("Live USD/EGP Rate", "سعر الدولار اليوم"),
        t(f"{live_usd:.2f} EGP", f"{live_usd:.2f} جنيه"),
        usd_sub,
        ORANGE,
    )

st.write("")

st.markdown(
    f'<div class="section-title section-title-lg">{t("Explore Food Intelligence", "استكشف وحدات المنصة")}</div>',
    unsafe_allow_html=True,
)
st.markdown(
    f'<div class="section-sub">{t("Select an analytical module to explore food prices and understand the factors influencing the Egyptian food market.", "اختر وحدة تحليلية لمتابعة أسعار الغذاء وفهم العوامل المؤثرة في السوق المصري.")}</div>',
    unsafe_allow_html=True,
)

for row_start in range(0, len(modules), 3):
    cols = st.columns(3, gap="medium")
    for offset, col in enumerate(cols):
        i = row_start + offset
        m = modules[i]
        with col:
            with st.container(key=f"card_{i}"):
                st.markdown(
                    f"""
                    <div class="m-top">
                        <div class="m-badge">{m['icon']}</div>
                        <div class="m-num">0{i + 1}</div>
                    </div>
                    <div class="m-title">{m['title']}</div>
                    <div class="m-desc">{m['desc']}</div>
                    """,
                    unsafe_allow_html=True,
                )
                st.page_link(m["page"], label=m["label"], use_container_width=True)
    st.write("")

with st.container(key="fw_card_ai_cta"):
    ai_l, ai_r = st.columns([3.4, 1.3], vertical_alignment="center")
    with ai_l:
        st.markdown(
            f"""
            <div class="m-title" style="margin-bottom:.35rem;"><span style="margin-inline-end:0.4rem;display:inline-block;">🤖</span>{t("FoodWise AI Assistant (عربي / English)", "مساعد فود وايز الذكي (عربي / English)")}</div>
            <div class="m-desc">
                {t(
                    "New to FoodWise Egypt? Ask our smart assistant in simple Arabic or English how the platform works, what each module shows, or check live price forecasts and risk alerts for any of the 57 commodities.",
                    "جديد على المنصة؟ اسأل المساعد الذكي بالعربي أو الإنجليزي عن فكرة المشروع، أو تفاصيل كل صفحة، أو أسعار وتوقعات ومخاطر أي سلعة من الـ 57 سلعة.",
                )}
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ai_r:
        st.page_link(
            "pages/7_AI_Assistant.py",
            label=t("Ask AI Assistant →", "اسأل المساعد الذكي ←"),
            width="stretch",
        )

footer(t("FoodWise Egypt • Food Price Intelligence Platform", "فود وايز مصر • منصة ذكاء أسعار الغذاء"))
