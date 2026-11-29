import inspect
from pathlib import Path
import streamlit as st

NAV_ITEMS = [
    ("main.py", "Dashboard", ":material/dashboard:"),
    ("pages/1_Market_Overview.py", "Market Overview", ":material/monitoring:"),
    ("pages/2_Price_Explorer.py", "Price Explorer", ":material/show_chart:"),
    ("pages/3_Price_Forecast.py", "Price Forecast", ":material/auto_awesome:"),
    ("pages/4_Economic_Impact.py", "Economic Impact", ":material/payments:"),
    ("pages/5_Weather_Impact.py", "Weather Impact", ":material/partly_cloudy_day:"),
    ("pages/6_Alerts_and_Risk.py", "Alerts & Risk", ":material/warning:"),
]

SIDEBAR_CSS = """
<style>

/* ---------- Hide Default Navigation ---------- */
[data-testid="stSidebarNav"] {
    display: none !important;
}

/* ---------- Sidebar Background ---------- */
section[data-testid="stSidebar"] {
    background: #141414;
    border-right: 1px solid #2B2B2B;
}

section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding: 1.5rem 1rem;
}

/* ---------- Sidebar Spacing ---------- */
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: .8rem;
}

/* ---------- Logo ---------- */
.side-logo {
    display: flex;
    align-items: center;
    gap: .7rem;
    font-size: 1.6rem;
    font-weight: 800;
    color: #FFFFFF;
    letter-spacing: -.5px;
    margin: .2rem 0 1.8rem .3rem;
}

.side-logo-icon {
    width: 42px;
    height: 42px;
    border-radius: 13px;
    background: #D4F25E;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.3rem;
}

/* ---------- Navigation Tabs ---------- */
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
    display: flex !important;
    align-items: center;
    background: #2B2B2B !important;
    border: 1px solid #383838 !important;
    border-radius: 16px !important;
    padding: .85rem 1.1rem !important;
    min-height: 54px;
    gap: .8rem;
    margin-bottom: 14px !important;
    transition: all .2s ease;
    box-sizing: border-box;
}

/* Tab Text and Icons */
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] * {
    color: #FFFFFF !important;
    font-weight: 500;
    font-size: .95rem;
}

/* Arrow */
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]::after {
    content: "→";
    margin-left: auto;
    color: #8A8A8E;
    font-size: 1.1rem;
    transition: transform .2s ease;
}

/* Hover */
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {
    background: #3A3A3A !important;
    border-color: #555555 !important;
}

section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover::after {
    transform: translateX(4px);
    color: #D4F25E;
}

/* ---------- Active Page (Guaranteed Lime #D4F25E) ---------- */
section[data-testid="stSidebar"] [class*="st-key-nav_active_"] a[data-testid="stPageLink-NavLink"],
section[data-testid="stSidebar"] [class*="st-key-nav_active_"] a[data-testid="stPageLink-NavLink"]:hover,
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"],
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"]:hover {
    background: #D4F25E !important;
    border-color: #D4F25E !important;
}

section[data-testid="stSidebar"] [class*="st-key-nav_active_"] a[data-testid="stPageLink-NavLink"] *,
section[data-testid="stSidebar"] [class*="st-key-nav_active_"] a[data-testid="stPageLink-NavLink"]:hover *,
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] * {
    color: #141414 !important;
    font-weight: 700 !important;
}

/* Active Arrow */
section[data-testid="stSidebar"] [class*="st-key-nav_active_"] a[data-testid="stPageLink-NavLink"]::after,
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"]::after {
    content: "↘";
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: #141414;
    color: #D4F25E !important;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: -.3rem -.4rem -.3rem auto;
    transform: none !important;
}

/* ---------- Bottom Card ---------- */
.st-key-side_card {
    background: #2B2B2B;
    border: 1px solid #3A3A3A;
    border-radius: 22px;
    padding: 1.3rem;
}

.side-badge-row {
    text-align: right;
}

.side-badge {
    display: inline-block;
    background: #D4F25E;
    color: #141414;
    font-size: .78rem;
    font-weight: 700;
    padding: .25rem .8rem;
    border-radius: 999px;
}

.side-card-title {
    font-size: 1.15rem;
    font-weight: 800;
    color: #FFFFFF;
    margin: .5rem 0 .3rem 0;
}

.side-card-desc {
    font-size: .85rem;
    color: #B5B5B5;
    line-height: 1.55;
    margin-bottom: .9rem;
}

/* Bottom Card Button */
section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"],
section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"][aria-current="page"] {
    background: #D4F25E !important;
    border: none !important;
    border-radius: 999px !important;
    padding: .7rem 1.2rem !important;
    min-height: auto;
    margin-bottom: 0 !important;
}

section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"] *,
section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"][aria-current="page"] * {
    color: #141414 !important;
    font-weight: 700 !important;
    font-size: .9rem;
}

/* Bottom Card Arrow */
section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"]::after,
section[data-testid="stSidebar"] .st-key-side_card a[data-testid="stPageLink-NavLink"][aria-current="page"]::after {
    content: "→";
    width: auto;
    height: auto;
    background: none;
    margin: 0 0 0 auto;
    color: #141414 !important;
    font-size: 1.1rem;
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

</style>
"""


def _get_caller_filename() -> str:
    """Detect the filename of the page calling render_sidebar()."""
    for frame_info in inspect.stack()[1:]:
        fname = frame_info.filename
        if fname and not fname.endswith("sidebar.py") and "streamlit" not in fname:
            return Path(fname).name
    return ""


def render_sidebar():
    current_file = _get_caller_filename()
    st.markdown(SIDEBAR_CSS, unsafe_allow_html=True)

    with st.sidebar:

        # Logo
        st.markdown(
            '<div class="side-logo">'
            '<div class="side-logo-icon">🌾</div>'
            'FoodWise</div>',
            unsafe_allow_html=True,
        )

        # Navigation
        for idx, (path, label, icon) in enumerate(NAV_ITEMS):
            is_active = Path(path).name == current_file
            if is_active:
                with st.container(key=f"nav_active_{idx}"):
                    st.page_link(
                        path,
                        label=label,
                        icon=icon,
                        use_container_width=True,
                    )
            else:
                st.page_link(
                    path,
                    label=label,
                    icon=icon,
                    use_container_width=True,
                )

        # Spacing before bottom card
        st.markdown(
            '<div style="height:8vh"></div>',
            unsafe_allow_html=True
        )

        # Bottom Card
        with st.container(key="side_card"):

            st.markdown(
                """
                <div class="side-badge-row">
                    <span class="side-badge">Live data</span>
                </div>

                <div class="side-card-title">
                    Food Price Intelligence
                </div>

                <div class="side-card-desc">
                    Track prices, forecasts and risks across Egypt's food market.
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.page_link(
                "pages/6_Alerts_and_Risk.py",
                label="View risk alerts",
                use_container_width=True
            )