import streamlit as st

from sidebar import render_sidebar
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
    page_title="FoodWise Egypt | Food Price Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Unique Module Grid Card CSS (Home Dashboard Only) ----------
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

/* Normal state */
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

/* Hover state */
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
</style>
"""

apply_theme(extra_css=CARD_CSS)
render_sidebar()

# ---------- Modules ----------
modules = [
    dict(icon="📊", title="Market Overview",
         desc="Get a comprehensive overview of food market performance.",
         page="pages/1_Market_Overview.py", label="Explore Market Overview",
         bg=INK, fg=WHITE, btn_bg=LIME, btn_fg=INK, badge="rgba(255,255,255,.12)"),
    dict(icon="📈", title="Price Explorer",
         desc="Analyze historical prices and compare commodities.",
         page="pages/2_Price_Explorer.py", label="Explore Price Trends",
         bg=LIME, fg=INK, btn_bg=INK, btn_fg=LIME, badge="rgba(20,20,20,.10)"),
    dict(icon="🔮", title="Price Forecasting",
         desc="Explore predicted food prices and future trends.",
         page="pages/3_Price_Forecast.py", label="View Forecasts",
         bg=ORANGE, fg=WHITE, btn_bg=INK, btn_fg=WHITE, badge="rgba(255,255,255,.20)"),
    dict(icon="💹", title="Economic Impact",
         desc="Understand how economic indicators influence food prices.",
         page="pages/4_Economic_Impact.py", label="Explore Economic Drivers",
         bg=LIME_SOFT, fg=INK, btn_bg=INK, btn_fg=WHITE, badge="rgba(20,20,20,.08)"),
    dict(icon="🌦️", title="Weather Impact",
         desc="Explore the relationship between climate conditions and food prices.",
         page="pages/5_Weather_Impact.py", label="Explore Weather Impact",
         bg=ORANGE_SOFT, fg=INK, btn_bg=ORANGE, btn_fg=WHITE, badge="rgba(20,20,20,.08)"),
    dict(icon="⚠️", title="Alerts & Risk",
         desc="Identify unusual price movements and potential market risks.",
         page="pages/6_Alerts_and_Risk.py", label="View Risk Alerts",
         bg=INK_2, fg=WHITE, btn_bg=ORANGE, btn_fg=WHITE, badge="rgba(255,255,255,.12)"),
]

# ---------- Hero ----------
hero(
    "🇪🇬 Egypt Food Market Intelligence",
    "🌾 FoodWise <span>Egypt</span>",
    "An integrated food price intelligence platform providing insights into "
    "market trends, price forecasts, economic drivers, and potential risks across Egypt.",
    large=True,
)

# ---------- Data & KPIs ----------
df = load_master_data()

if df.empty:
    st.warning(
        "Processed dataset not found yet. "
        "Run `python scripts/build_dataset.py` first."
    )
else:
    df = df.sort_values("date")
    latest_row = df.iloc[-1]
    months = df["date"].dt.to_period("M").nunique()

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    kpi(c1, "Tracked Commodities", df["filter_id"].nunique(), "Across all categories", INK)
    kpi(c2, "Timeline Coverage", f"{months} Months",
        f"{df['date'].min().year} – {df['date'].max().year}", LIME)
    kpi(c3, "Latest Data Point", df["date"].max().strftime("%B %Y"), "Most recent record", INK_2)
    kpi(c4, "Latest USD/EGP (CBE)", f"{latest_row['usd_sell_end']:.2f} EGP", "Central Bank of Egypt", ORANGE)

st.write("")

# ---------- Modules ----------
st.markdown('<div class="section-title section-title-lg">Explore Food Intelligence</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-sub">Select an analytical module to explore food prices and '
    "understand the factors influencing the Egyptian food market.</div>",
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
                st.page_link(m["page"], label=f"{m['label']} →", use_container_width=True)
    st.write("")

# ---------- AI Assistant Banner ----------
with st.container(key="fw_card_ai_cta"):
    ai_l, ai_r = st.columns([3.4, 1.3], vertical_alignment="center")
    with ai_l:
        st.markdown(
            """
            <div class="m-title" style="margin-bottom:.25rem;">🤖 FoodWise AI Assistant (عربي / English)</div>
            <div class="m-desc" style="min-height:0;margin-bottom:0;">
                New to FoodWise Egypt? Ask our smart assistant in simple Arabic or English how the platform works,
                what each module shows, or check live price forecasts and risk alerts for any of the 57 commodities.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ai_r:
        st.page_link("pages/7_AI_Assistant.py", label="Ask AI Assistant →", width="stretch")

footer()
