"""AI Assistant page for the FoodWise Egypt Streamlit dashboard."""
from pathlib import Path
import os
import sys

import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = APP_DIR.parent
for p in (str(APP_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from i18n import get_lang, is_ar, t
from sidebar import render_sidebar
from src import chatbot
from theme import apply_theme, card, card_header, footer, hero

st.set_page_config(
    page_title=t("AI Assistant | FoodWise Egypt", "المساعد الذكي | فود وايز مصر"),
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

CHAT_CSS = """
<style>
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
    line-height: 1.68;
}
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
    unicode-bidi: plaintext;
    text-align: start;
}
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ul,
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] ol {
    padding-inline-start: 1.35rem;
}
</style>
"""

render_sidebar()
apply_theme(extra_css=CHAT_CSS)


@st.cache_data(ttl=600, show_spinner=False)
def _get_snapshot() -> dict:
    return chatbot.build_data_snapshot(ROOT_DIR)


def _get_api_key() -> str | None:
    try:
        key = st.secrets.get("GEMINI_API_KEY")
        if key:
            return str(key)
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY")


snapshot = _get_snapshot()
api_key = _get_api_key()
ar = is_ar()
lang = get_lang()

hero(
    t("🤖 SMART BILINGUAL GUIDE", "🤖 المرشد الذكي ثنائي اللغة"),
    t("FoodWise <span>AI Assistant</span>", "مساعد <span>فود وايز</span> الذكي"),
    t(
        "Ask anything about how FoodWise Egypt works, what each analytical page shows, or live food price forecasts and risks.",
        "اسألني بالعربي أو بالإنجليزي عن فكرة مشروع فود وايز مصر، وإزاي تستفيد من كل صفحة، أو عن توقعات أسعار السلع ومستويات الخطر.",
    ),
)

with card("ai_intro"):
    h_l, h_r = st.columns([4, 1.2], vertical_alignment="center")
    with h_l:
        card_header(
            t("Your Smart Market & Platform Guide", "مساعدك الذكي لفهم السوق والمنصة"),
            t(
                f"Connected to {snapshot['n_commodities']} commodities ({snapshot['date_min']} – {snapshot['date_max']}) · Forecast target: {snapshot['forecast_month']}",
                f"متصل ببيانات {snapshot['n_commodities']} سلعة ({snapshot['date_min']} – {snapshot['date_max']}) · التوقع الحالي: {snapshot['forecast_month']}",
            ),
            badge=t("LIVE AI GUIDE", "متصل ببيانات المنصة") if api_key else t("OFFLINE MODE", "الوضع المحلي"),
            badge_variant="lime" if api_key else "neutral",
        )
    with h_r:
        if st.button(t("Clear chat 🗑️", "مسح المحادثة 🗑️"), width="stretch", key="ai_clear"):
            st.session_state["ai_messages"] = []
            st.rerun()

    st.caption(t("Try a quick question or type your own below:", "جرّب سؤالاً سريعاً أو اكتب سؤالك بالأسفل:"))
    quick_prompts = (
        [
            "اشرحلي فكرة المشروع ببساطة وإزاي بيساعد المستخدم العادي؟",
            "إيه الموجود في كل وحدة تحليلية من وحدات المنصة؟",
            "إيه أكتر السلع المتوقع سعرها يزيد الشهر الجاي؟",
            "قولي حالة السوق والدولار والتضخم حالياً بالأرقام",
        ]
        if ar
        else [
            "Explain the project idea simply and how it helps everyday users",
            "What can I explore on each of the six dashboard pages?",
            "Which food commodities are expected to rise most next month?",
            "Summarize the latest market, USD/EGP, and inflation numbers",
        ]
    )
    q_cols = st.columns(2, gap="small")
    clicked_prompt: str | None = None
    for idx, qp in enumerate(quick_prompts):
        with q_cols[idx % 2]:
            if st.button(qp, key=f"ai_qp_{idx}", width="stretch"):
                clicked_prompt = qp

if "ai_messages" not in st.session_state:
    st.session_state["ai_messages"] = []

welcome_text = (
    "أهلاً بك في **فود وايز مصر** 🌾\n\n"
    "أنا هنا علشان أشرحلك ببساطة فكرة المشروع، وإزاي تستخدم كل صفحة في الموقع، "
    "وأجاوبك بالأرقام الحقيقية عن أسعار الـ 57 سلعة وتوقعات الشهر القادم ومستويات الخطر.\n\n"
    "اسألني بالعربي أو بالإنجليزي، أو اختار أي سؤال جاهز من فوق!"
    if ar
    else "Welcome to **FoodWise Egypt** 🌾\n\n"
    "I can explain how the platform works in plain language, walk you through each of the analytical modules, "
    "and answer questions using live figures across all **57 tracked food commodities**, next-month forecasts, and risk alerts.\n\n"
    "Pick a quick question above or type your own below!"
)

with st.chat_message("assistant"):
    st.markdown(welcome_text)

for msg in st.session_state["ai_messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input(
    t(
        "Ask about FoodWise, any page, or a commodity (e.g., What is the forecast for Tomatoes?)...",
        "اكتب سؤالك هنا بالعربي أو بالإنجليزي (مثال: توقع سعر الطماطم إيه؟)...",
    )
)
prompt = clicked_prompt or user_input

if prompt:
    st.session_state["ai_messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner(t("Preparing grounded answer from platform data...", "جاري تجهيز الإجابة من بيانات المنصة...")):
            prior = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state["ai_messages"][:-1]
            ]
            answer, source_lbl = chatbot.ask_foodwise_assistant(
                question=prompt,
                history=prior,
                snapshot=snapshot,
                api_key=api_key,
                lang=lang,
            )
        st.markdown(answer)

    st.session_state["ai_messages"].append(
        {"role": "assistant", "content": answer, "source": source_lbl}
    )

footer(t("FoodWise Egypt • Food Price Intelligence Platform", "فود وايز مصر • منصة ذكاء أسعار الغذاء"))
