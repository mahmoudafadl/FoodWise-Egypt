"""AI Assistant page for the FoodWise Egypt Streamlit dashboard."""
from pathlib import Path
import sys
import os

import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = APP_DIR.parent
for p in (str(APP_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from sidebar import render_sidebar
from src import chatbot
from theme import apply_theme, card, card_header, footer, hero

st.set_page_config(
    page_title="AI Assistant | FoodWise Egypt",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

CHAT_CSS = """
<style>
div[data-testid="stChatMessage"] {
    background: #FFFFFF;
    border: 1px solid #DCDCDC;
    border-radius: 20px;
    padding: 0.9rem 1.15rem;
    margin-bottom: 0.65rem;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03);
}
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
    direction: auto;
    unicode-bidi: plaintext;
    line-height: 1.65;
}
</style>
"""

apply_theme(extra_css=CHAT_CSS)
render_sidebar()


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

hero(
    "🤖 SMART ARABIC & ENGLISH GUIDE",
    "FoodWise <span>AI Assistant</span>",
    "Ask anything in Arabic or English about how FoodWise Egypt works, what each page shows, or live food price forecasts and risks.",
)

with card("ai_intro"):
    h_l, h_r = st.columns([4, 1.2], vertical_alignment="center")
    with h_l:
        card_header(
            "مساعدك الذكي لفهم السوق والمنصة",
            f"متصل ببيانات {snapshot['n_commodities']} سلعة ({snapshot['date_min']} – {snapshot['date_max']}) وتوقعات شهر {snapshot['forecast_month']}",
            badge="GEMINI LIVE" if api_key else "OFFLINE MODE",
            badge_variant="lime" if api_key else "neutral",
        )
    with h_r:
        if st.button("مسح المحادثة 🗑️", width="stretch", key="ai_clear"):
            st.session_state["ai_messages"] = []
            st.rerun()

    st.caption("جرّب سؤالاً سريعاً أو اكتب سؤالك بالأسفل:")
    quick_prompts = [
        "اشرحلي فكرة المشروع ببساطة وإزاي بيساعد المستخدم العادي؟",
        "إيه الموجود في كل صفحة من صفحات الموقع الستة؟",
        "إيه أكتر السلع المتوقع سعرها يزيد الشهر الجاي؟",
        "قولي حالة السوق والدولار والتضخم حالياً بالأرقام",
    ]
    q_cols = st.columns(2, gap="small")
    clicked_prompt: str | None = None
    for idx, qp in enumerate(quick_prompts):
        with q_cols[idx % 2]:
            if st.button(qp, key=f"ai_qp_{idx}", width="stretch"):
                clicked_prompt = qp

if "ai_messages" not in st.session_state:
    st.session_state["ai_messages"] = [
        {
            "role": "assistant",
            "content": (
                "أهلاً بك في **FoodWise Egypt** 🌾\n\n"
                "أنا هنا علشان أشرحلك ببساطة فكرة المشروع، وإزاي تستخدم كل صفحة في الموقع، "
                "وأجاوبك بالأرقام الحقيقية عن أسعار الـ 57 سلعة وتوقعات الشهر القادم ومستويات الخطر.\n\n"
                "اسألني بالعربي أو بالإنجليزي، أو اختار أي سؤال جاهز من فوق!"
            ),
            "source": "Welcome",
        }
    ]

for msg in st.session_state["ai_messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("source") and msg["source"] != "Welcome":
            st.caption(f"Source: {msg['source']}")

user_input = st.chat_input("اكتب سؤالك هنا بالعربي أو بالإنجليزي (مثال: توقع سعر الطماطم إيه؟)...")
prompt = clicked_prompt or user_input

if prompt:
    st.session_state["ai_messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("جاري تجهيز الإجابة من بيانات المنصة..."):
            prior = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state["ai_messages"][:-1]
                if m.get("source") != "Welcome"
            ]
            answer, source_lbl = chatbot.ask_foodwise_assistant(
                question=prompt,
                history=prior,
                snapshot=snapshot,
                api_key=api_key,
            )
        st.markdown(answer)
        st.caption(f"Source: {source_lbl}")

    st.session_state["ai_messages"].append(
        {"role": "assistant", "content": answer, "source": source_lbl}
    )

footer()
