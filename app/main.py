import streamlit as st
from utils import load_master_data
from sidebar import render_sidebar 

st.set_page_config(
    page_title="FoodWise Egypt | Food Price Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

render_sidebar()

# ---------- Palette (Ink / Lime / Orange + shades) ----------
INK, INK_2 = "#141414", "#2B2B2B"
LIME, LIME_SOFT = "#D4F25E", "#E9F7A5"
ORANGE, ORANGE_SOFT = "#FF5A1F", "#FFD6C4"
WHITE = "#FFFFFF"

# ---------- Modules ----------
# bg, fg (text), btn_bg, btn_fg, badge_bg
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

# ---------- Base CSS ----------
BASE_CSS = """
<style>
.stApp, [data-testid="stAppViewContainer"] { background: #F4F4F4; color: #141414; }
[data-testid="stHeader"] { background: transparent; }
 
.block-container { padding-top: 2rem; max-width: 1200px; }
footer, #MainMenu { visibility: hidden; }

/* Hero */
.hero {
    background:
        radial-gradient(circle at 92% 12%, rgba(255,90,31,.45), transparent 38%),
        radial-gradient(circle at 78% 105%, rgba(212,242,94,.30), transparent 42%),
        #141414;
    border-radius: 32px; padding: 3rem 2.6rem; color: #fff; margin-bottom: 1.6rem;
}
.hero .badge {
    display: inline-block; background: #D4F25E; color: #141414;
    padding: .35rem 1rem; border-radius: 999px; font-size: .82rem; font-weight: 700; margin-bottom: 1.1rem;
}
.hero h1 { color: #fff; font-size: 3.2rem; font-weight: 800; letter-spacing: -1px; margin: 0 0 .7rem 0; line-height: 1.1; }
.hero h1 span { color: #D4F25E; }
.hero p { color: rgba(255,255,255,.72); font-size: 1.1rem; max-width: 720px; margin: 0; line-height: 1.7; }

/* KPI cards (same height) */
.kpi {
    height: 132px; box-sizing: border-box; background: #fff;
    border: 1px solid #E3E3E3; border-radius: 24px; padding: 1.1rem 1.3rem;
    display: flex; flex-direction: column; justify-content: center; gap: .2rem;
}
.kpi-label { font-size: .86rem; color: #6B6B6B; display: flex; align-items: center; gap: .5rem; }
.kpi-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.kpi-value { font-size: 1.75rem; font-weight: 800; color: #141414; line-height: 1.2; letter-spacing: -.5px; }
.kpi-sub { font-size: .8rem; color: #8A8A8E; }

/* Section heading */
.section-title { font-size: 2rem; font-weight: 800; color: #141414; letter-spacing: -.5px; margin: .3rem 0 .2rem 0; }
.section-sub { color: #8A8A8E; font-size: 1.05rem; margin-bottom: 1.3rem; }

/* Module card content */
.m-top { display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 2.2rem; }
.m-badge { width: 56px; height: 56px; border-radius: 18px; display: flex; align-items: center; justify-content: center; font-size: 1.8rem; }
.m-num { font-size: .95rem; font-weight: 700; opacity: .45; }
.m-title { font-size: 1.4rem; font-weight: 800; letter-spacing: -.3px; margin: 0 0 .4rem 0; }
.m-desc { font-size: .95rem; opacity: .75; min-height: 3.2rem; line-height: 1.6; margin-bottom: 1.2rem; }

.footer-note { text-align: center; color: #8A8A8E; font-size: .85rem; padding: 1rem 0 .5rem 0; }
</style>
"""

CARD_CSS = """
<style>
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

st.markdown(BASE_CSS, unsafe_allow_html=True)
st.markdown(CARD_CSS, unsafe_allow_html=True)

st.markdown(BASE_CSS, unsafe_allow_html=True)
st.markdown(CARD_CSS, unsafe_allow_html=True)
st.markdown(BASE_CSS, unsafe_allow_html=True)
st.markdown(
    "<style>"
    + "".join(
        CARD_CSS.replace("@@K@@", str(i))
        .replace("@@BG@@", m["bg"])
        .replace("@@FG@@", m["fg"])
        .replace("@@BTNBG@@", m["btn_bg"])
        .replace("@@BTNFG@@", m["btn_fg"])
        .replace("@@BADGE@@", m["badge"])
        for i, m in enumerate(modules)
    )
    + "</style>",
    unsafe_allow_html=True,
)

# ---------- Hero ----------
st.markdown(
    """
    <div class="hero">
        <div class="badge">🇪🇬 Egypt Food Market Intelligence</div>
        <h1>🌾 FoodWise <span>Egypt</span></h1>
        <p>An integrated food price intelligence platform providing insights into
        market trends, price forecasts, economic drivers, and potential risks across Egypt.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Data & KPIs ----------
df = load_master_data()


def kpi(col, label, value, sub, dot):
    col.markdown(
        f"""
        <div class="kpi">
            <div class="kpi-label"><span class="kpi-dot" style="background:{dot}"></span>{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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
st.markdown('<div class="section-title">Explore Food Intelligence</div>', unsafe_allow_html=True)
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

st.markdown(
    '<div class="footer-note">FoodWise Egypt • Food Price Intelligence Platform</div>',
    unsafe_allow_html=True,
)
