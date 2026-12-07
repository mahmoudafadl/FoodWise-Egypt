import inspect
from pathlib import Path
import streamlit as st

from i18n import LANG_LABELS, LANG_OPTIONS, get_lang, is_ar

NAV_ITEMS = [
    ("main.py", "Dashboard", "لوحة التحكم", ":material/dashboard:"),
    ("pages/1_Market_Overview.py", "Market Overview", "نظرة عامة على السوق", ":material/monitoring:"),
    ("pages/2_Price_Explorer.py", "Price Explorer", "مستكشف الأسعار", ":material/show_chart:"),
    ("pages/3_Price_Forecast.py", "Price Forecast", "توقعات الأسعار", ":material/auto_awesome:"),
    ("pages/4_Economic_Impact.py", "Economic Impact", "التأثير الاقتصادي", ":material/payments:"),
    ("pages/5_Weather_Impact.py", "Weather Impact", "تأثير الطقس", ":material/partly_cloudy_day:"),
    ("pages/6_Alerts_and_Risk.py", "Alerts & Risk", "التنبيهات والمخاطر", ":material/warning:"),
    ("pages/7_AI_Assistant.py", "AI Assistant", "المساعد الذكي", ":material/smart_toy:"),
]

SIDEBAR_CSS = """
<style>

/* ---------- Hide Default Navigation & Zero-Space Script Frame ---------- */
[data-testid="stSidebarNav"] {
    display: none !important;
}
div[data-testid="stElementContainer"]:has(iframe[tabindex="-1"]),
div.element-container:has(iframe[tabindex="-1"]) {
    position: fixed !important;
    width: 0 !important;
    height: 0 !important;
    overflow: hidden !important;
    opacity: 0 !important;
    pointer-events: none !important;
    margin: 0 !important;
    padding: 0 !important;
}

/* ---------- Sidebar Shell, Width & Viewport Layout ---------- */
section[data-testid="stSidebar"] {
    background: #141414;
    border-right: 1px solid #2B2B2B;
}

section[data-testid="stSidebar"][aria-expanded="true"] {
    width: 276px !important;
    min-width: 262px !important;
    max-width: 292px !important;
    flex-shrink: 0 !important;
}
@media (max-width: 640px) {
    section[data-testid="stSidebar"][aria-expanded="true"] {
        width: min(276px, 84vw) !important;
        min-width: 0 !important;
        max-width: 84vw !important;
    }
}

[data-testid="stMain"] {
    flex: 1 1 0% !important;
    min-width: 0 !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    position: relative;
    padding: 0.75rem 1rem 0.9rem 1rem !important;
    overflow-y: auto !important;
    overflow-x: hidden !important;
}

/* Position collapse (<<) button inline on the same row as the FoodWise logo */
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
    position: absolute !important;
    top: 0.75rem !important;
    right: 1rem !important;
    left: auto !important;
    width: auto !important;
    height: 36px !important;
    min-height: 36px !important;
    margin: 0 !important;
    padding: 0 !important;
    z-index: 20 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: flex-end !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {
    width: 34px !important;
    height: 34px !important;
    border-radius: 10px !important;
    background: #232326 !important;
    border: 1px solid rgba(212, 242, 94, 0.35) !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    color: #D4F25E !important;
    transition: background 0.18s ease, border-color 0.18s ease, color 0.18s ease !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button span,
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button svg,
section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button * {
    color: inherit !important;
    fill: currentColor !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover {
    background: #D4F25E !important;
    border-color: #D4F25E !important;
    color: #141414 !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding: 0 !important;
    display: flex;
    flex-direction: column;
    min-height: calc(100vh - 1.65rem);
    min-height: calc(100dvh - 1.65rem);
}

section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div {
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
}

section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {
    flex: 1 1 auto;
}

section[data-testid="stSidebar"] [data-testid="stLayoutWrapper"]:has(> .st-key-side_card),
section[data-testid="stSidebar"] .st-key-side_card {
    margin-top: auto !important;
}

/* ---------- Sidebar Vertical Flow ---------- */
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.42rem !important;
}

section[data-testid="stSidebar"] [data-testid="stElementContainer"],
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(> .stPageLink) {
    margin-top: 0 !important;
    margin-bottom: 0 !important;
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    margin-bottom: 0 !important;
}

/* ---------- Language Switcher inside Dark Sidebar ---------- */
section[data-testid="stSidebar"] div[data-testid="stButtonGroup"] {
    background: #222222 !important;
    border: 1px solid #383838 !important;
    border-radius: 999px !important;
    padding: 3px !important;
    margin-bottom: 0.35rem !important;
}
section[data-testid="stSidebar"] div[data-testid="stButtonGroup"] button {
    background: transparent !important;
    color: #B5B5B5 !important;
    font-size: 0.78rem !important;
    font-weight: 700 !important;
    min-height: 28px !important;
    padding: 0.15rem 0.6rem !important;
}
section[data-testid="stSidebar"] div[data-testid="stButtonGroup"] button[aria-checked="true"],
section[data-testid="stSidebar"] div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] {
    background: #D4F25E !important;
    color: #141414 !important;
}
section[data-testid="stSidebar"] div[data-testid="stButtonGroup"] button[aria-checked="true"] *,
section[data-testid="stSidebar"] div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] * {
    color: #141414 !important;
}

/* ---------- Logo Row ---------- */
.side-logo {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    min-height: 36px;
    padding-right: 2.35rem;
    font-size: 1.12rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -0.4px;
    margin: 0 0 0.45rem 0;
    white-space: nowrap;
}

.side-logo-icon {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: #D4F25E;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.1rem;
    flex-shrink: 0;
}

section[data-testid="stSidebar"] [class*="st-key-nav_active_"],
section[data-testid="stSidebar"] [class*="st-key-nav_ai_"] {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    margin: 0 !important;
    box-shadow: none !important;
}

/* ---------- Navigation Tabs ---------- */
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
    display: flex !important;
    align-items: center;
    width: 100% !important;
    background: #2B2B2B !important;
    border: 1px solid #383838 !important;
    border-radius: 12px !important;
    padding: 0.5rem 0.875rem !important;
    min-height: 40px !important;
    gap: 0.6rem;
    margin: 0 !important;
    transition: all 0.2s ease;
    box-sizing: border-box;
}

section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] * {
    color: #FFFFFF !important;
    font-weight: 500;
    font-size: 0.88rem !important;
    line-height: 1.25 !important;
}

section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]::after {
    content: "→";
    margin-left: auto;
    padding-left: 0.5rem;
    color: #8A8A8E;
    font-size: 0.95rem;
    line-height: 1;
    transition: transform 0.2s ease;
    flex-shrink: 0;
}

section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {
    background: #3A3A3A !important;
    border-color: #555555 !important;
}

section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover::after {
    transform: translateX(3px);
    color: #D4F25E;
}

/* ---------- Highlighted & Animated AI Assistant Tab ---------- */
@keyframes aiGlowPulse {
    0%, 100% {
        box-shadow: 0 0 0 0 rgba(212, 242, 94, 0.30), 0 0 12px rgba(255, 90, 31, 0.20);
        border-color: rgba(212, 242, 94, 0.55);
    }
    50% {
        box-shadow: 0 0 0 4px rgba(212, 242, 94, 0.08), 0 0 18px rgba(212, 242, 94, 0.42);
        border-color: #FF5A1F;
    }
}

@keyframes aiGradientFlow {
    0%   { background-position: 0% 50%; }
    50%  { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

section[data-testid="stSidebar"] .st-key-nav_ai_7 a[data-testid="stPageLink-NavLink"] {
    background: linear-gradient(115deg, #1E2414, #2B2B2B, #301E17, #1E2414) !important;
    background-size: 260% 260% !important;
    border: 1.5px solid #D4F25E !important;
    animation: aiGlowPulse 2.6s ease-in-out infinite, aiGradientFlow 6s ease infinite !important;
}

section[data-testid="stSidebar"] .st-key-nav_ai_7 a[data-testid="stPageLink-NavLink"] * {
    color: #D4F25E !important;
    font-weight: 700 !important;
}

section[data-testid="stSidebar"] .st-key-nav_ai_7 a[data-testid="stPageLink-NavLink"]::after {
    content: "✦";
    color: #FF5A1F !important;
    font-size: 1rem;
    font-weight: 800;
}

section[data-testid="stSidebar"] .st-key-nav_ai_7 a[data-testid="stPageLink-NavLink"]:hover {
    transform: translateY(-1px);
    border-color: #FF5A1F !important;
}

/* ---------- Active Page (Guaranteed Lime #D4F25E) ---------- */
section[data-testid="stSidebar"] [class*="st-key-nav_active_"] a[data-testid="stPageLink-NavLink"],
section[data-testid="stSidebar"] [class*="st-key-nav_active_"] a[data-testid="stPageLink-NavLink"]:hover,
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"],
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"]:hover {
    background: #D4F25E !important;
    border-color: #D4F25E !important;
    animation: none !important;
    box-shadow: none !important;
}

section[data-testid="stSidebar"] [class*="st-key-nav_active_"] a[data-testid="stPageLink-NavLink"] *,
section[data-testid="stSidebar"] [class*="st-key-nav_active_"] a[data-testid="stPageLink-NavLink"]:hover *,
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] * {
    color: #141414 !important;
    font-weight: 700 !important;
}

section[data-testid="stSidebar"] [class*="st-key-nav_active_"] a[data-testid="stPageLink-NavLink"]::after,
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"]::after {
    content: "↘";
    width: 24px;
    height: 24px;
    border-radius: 50%;
    background: #141414;
    color: #D4F25E !important;
    font-weight: 800;
    font-size: 0.82rem;
    padding-left: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: -0.15rem -0.25rem -0.15rem auto;
    transform: none !important;
}

/* ---------- Bottom Card ---------- */
.st-key-side_card {
    background: #2B2B2B;
    border: 1px solid #3A3A3A;
    border-radius: 16px;
    padding: 0.95rem 1rem !important;
    box-sizing: border-box;
}

.st-key-side_card [data-testid="stVerticalBlock"] {
    gap: 0.55rem !important;
}

.side-badge-row {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 0.2rem;
}

.side-badge {
    display: inline-block;
    background: #D4F25E;
    color: #141414;
    font-size: 0.7rem;
    font-weight: 700;
    padding: 0.16rem 0.62rem;
    border-radius: 999px;
}

.side-card-title {
    font-size: 0.98rem;
    font-weight: 800;
    color: #FFFFFF;
    margin: 0 0 0.25rem 0;
    line-height: 1.25;
}

.side-card-desc {
    font-size: 0.78rem;
    color: #B5B5B5;
    line-height: 1.42;
    margin: 0;
    padding-bottom: 0.3rem;
}

section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"],
section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"][aria-current="page"] {
    background: #D4F25E !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 0.5rem 0.95rem !important;
    min-height: 36px !important;
    margin: 0 !important;
}

section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"] *,
section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"][aria-current="page"] * {
    color: #141414 !important;
    font-weight: 700 !important;
    font-size: 0.84rem !important;
}

section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"]::after,
section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"][aria-current="page"]::after {
    content: "→";
    width: auto;
    height: auto;
    background: none;
    margin: 0 0 0 auto;
    color: #141414 !important;
    font-size: 0.95rem;
    display: block;
}

section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"]:hover {
    background: #FF5A1F !important;
}

section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"]:hover * {
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"]:hover::after {
    color: #FFFFFF !important;
}

@media (max-height: 760px) {
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding: 0.5rem 0.9rem 0.65rem 0.9rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
        top: 0.5rem !important;
        right: 0.9rem !important;
    }
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.32rem !important;
    }
    .side-logo {
        font-size: 1.06rem;
        margin-bottom: 0.25rem;
    }
    .side-logo-icon {
        width: 30px;
        height: 30px;
        font-size: 1rem;
    }
    section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
        min-height: 35px !important;
        padding: 0.36rem 0.8rem !important;
        border-radius: 10px !important;
    }
    .st-key-side_card {
        padding: 0.75rem 0.85rem !important;
    }
}
</style>
"""

SIDEBAR_RTL_CSS = """
<style>
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
    direction: rtl;
    text-align: right;
}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]::after {
    content: "←";
    margin-left: 0;
    margin-right: auto;
    padding-left: 0;
    padding-right: 0.5rem;
}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover::after {
    transform: translateX(-3px);
}
section[data-testid="stSidebar"] [class*="st-key-nav_active_"] a[data-testid="stPageLink-NavLink"]::after,
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"]::after {
    content: "↙";
    margin: -0.15rem auto -0.15rem -0.25rem;
    padding-right: 0;
}
.st-key-side_card,
.st-key-side_card [data-testid="stMarkdownContainer"],
.st-key-side_card .side-card-title,
.st-key-side_card .side-card-desc {
    direction: rtl !important;
    text-align: right !important;
    width: 100% !important;
}
.st-key-side_card .side-badge-row {
    justify-content: flex-start !important;
}
section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"]::after,
section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"][aria-current="page"]::after {
    content: "←";
    margin: 0 auto 0 0;
    padding-right: 0;
}
</style>
"""


def _get_caller_filename() -> str:
    """Detect the filename of the page calling render_sidebar()."""
    for frame_info in inspect.stack()[1:]:
        fname = frame_info.filename
        if fname and not fname.endswith("sidebar.py") and "streamlit" not in fname:
            return Path(fname).name
    return ""


def _on_lang_change() -> None:
    chosen = st.session_state.get("_fw_lang_ctrl")
    if chosen in LANG_OPTIONS:
        st.session_state["fw_lang"] = chosen
    else:
        st.session_state["_fw_lang_ctrl"] = st.session_state.get("fw_lang", "AR")


def render_sidebar():
    current_file = _get_caller_filename()
    cur_lang = get_lang()
    ar = is_ar()

    st.markdown(SIDEBAR_CSS, unsafe_allow_html=True)
    if ar:
        st.markdown(SIDEBAR_RTL_CSS, unsafe_allow_html=True)

    with st.sidebar:
        # Logo
        st.markdown(
            '<div class="side-logo">'
            '<div class="side-logo-icon">🌾</div>'
            'FoodWise Egypt</div>',
            unsafe_allow_html=True,
        )

        # Language Switcher (EN / العربية) - widget key kept separate from persistent fw_lang
        st.session_state["_fw_lang_ctrl"] = cur_lang
        st.segmented_control(
            "Language",
            options=LANG_OPTIONS,
            format_func=lambda opt: LANG_LABELS.get(opt, opt),
            selection_mode="single",
            key="_fw_lang_ctrl",
            on_change=_on_lang_change,
            label_visibility="collapsed",
            width="stretch",
        )

        # Navigation
        for idx, (path, label_en, label_ar, icon) in enumerate(NAV_ITEMS):
            label = label_ar if ar else label_en
            is_active = Path(path).name == current_file
            is_ai = Path(path).name == "7_AI_Assistant.py"
            if is_active:
                with st.container(key=f"nav_active_{idx}"):
                    st.page_link(path, label=label, icon=icon, width="stretch")
            elif is_ai:
                with st.container(key=f"nav_ai_{idx}"):
                    st.page_link(path, label=label, icon=icon, width="stretch")
            else:
                st.page_link(path, label=label, icon=icon, width="stretch")

        # Bottom Card
        with st.container(key="side_card"):
            badge_txt = "بيانات حية" if ar else "Live data"
            card_title = "ذكاء أسعار الغذاء" if ar else "Food Price Intelligence"
            card_desc = (
                "تابع الأسعار والتوقعات والمخاطر عبر سوق الغذاء المصري."
                if ar
                else "Track prices, forecasts and risks across Egypt's food market."
            )
            btn_label = "عرض تنبيهات المخاطر" if ar else "View risk alerts"

            st.markdown(
                f"""
                <div class="side-badge-row">
                    <span class="side-badge">{badge_txt}</span>
                </div>
                <div class="side-card-title">{card_title}</div>
                <div class="side-card-desc">{card_desc}</div>
                """,
                unsafe_allow_html=True,
            )

            st.page_link("pages/6_Alerts_and_Risk.py", label=btn_label, width="stretch")

    st.iframe(
        """
        <script>
        (function () {
            const win = window.parent;
            const doc = win.document;

            function closeMobileSidebar() {
                if (win.innerWidth > 768) return true;
                const sidebar = doc.querySelector('section[data-testid="stSidebar"]');
                if (!sidebar || sidebar.getAttribute('aria-expanded') !== 'true') {
                    win.__fwPendingSidebarClose = 0;
                    return true;
                }
                const btn = sidebar.querySelector(
                    '[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarHeader"] button, button[aria-label*="Close"], button[aria-label*="Collapse"]'
                );
                if (btn) {
                    btn.click();
                    return true;
                }
                return false;
            }

            function scheduleCloseRetries() {
                [120, 320, 650].forEach(function (delay) {
                    win.setTimeout(function () {
                        if (!win.__fwPendingSidebarClose) return;
                        if (Date.now() - win.__fwPendingSidebarClose > 3000) {
                            win.__fwPendingSidebarClose = 0;
                            return;
                        }
                        closeMobileSidebar();
                    }, delay);
                });
            }

            if (win.__fwPendingSidebarClose && Date.now() - win.__fwPendingSidebarClose <= 3000) {
                win.setTimeout(closeMobileSidebar, 60);
                scheduleCloseRetries();
            }

            if (win.__fwMobileSidebarClickHandler) {
                doc.removeEventListener('click', win.__fwMobileSidebarClickHandler, true);
            }
            win.__fwMobileSidebarClickHandler = function (e) {
                if (win.innerWidth > 768) return;
                const target = e.target;
                if (!target || !target.closest) return;
                const inSidebar = target.closest('section[data-testid="stSidebar"]');
                if (!inSidebar) return;
                const clickedNavOrLang = target.closest(
                    'a[data-testid="stPageLink-NavLink"], div[data-testid="stButtonGroup"] button'
                );
                if (!clickedNavOrLang) return;
                win.__fwPendingSidebarClose = Date.now();
                scheduleCloseRetries();
            };
            doc.addEventListener('click', win.__fwMobileSidebarClickHandler, true);
        })();
        </script>
        """,
        width=1,
        height=1,
        tab_index=-1,
    )
