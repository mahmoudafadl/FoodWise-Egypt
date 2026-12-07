"""Shared FoodWise Egypt Design System (Ink / Lime / Orange) for all Streamlit pages."""
from __future__ import annotations

import html
import plotly.graph_objects as go
import streamlit as st

# ---------- Core Brand Palette (Single Source of Truth) ----------
INK, INK_2 = "#141414", "#2B2B2B"
LIME, LIME_SOFT, LIME_DARK = "#D4F25E", "#E9F7A5", "#6F8F00"
ORANGE, ORANGE_SOFT = "#FF5A1F", "#FFD6C4"
WHITE = "#FFFFFF"
GREY_BG, GREY_LINE, GREY_BORDER, GREY_TEXT, GREY_LABEL = (
    "#F4F4F4",
    "#E3E3E3",
    "#DCDCDC",
    "#8A8A8E",
    "#6B6B6B",
)

# Multi-series chart palette derived strictly from Ink / Orange / Lime / Slate
CHART_PALETTE = [INK, ORANGE, LIME_DARK, "#52525B", "#FF8C5A"]

THEME_CSS = """
<style>
/* ---------- Base Canvas & Typography ---------- */
.stApp, [data-testid="stAppViewContainer"] { background: #F4F4F4; color: #141414; }
[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
    padding: 0 !important;
    overflow: visible !important;
}
[data-testid="stHeader"]:has(button[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"]) {
    height: 2.75rem !important;
    min-height: 2.75rem !important;
}
/* Collapsed sidebar expand button (FoodWise Ink + Lime pill/square) */
button[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button {
    background: #141414 !important;
    color: #D4F25E !important;
    border: 1.5px solid #D4F25E !important;
    border-radius: 12px !important;
    width: 40px !important;
    height: 40px !important;
    min-width: 40px !important;
    min-height: 40px !important;
    padding: 0 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: 0 3px 10px rgba(20, 20, 20, 0.16) !important;
    transition: background .18s ease, border-color .18s ease, transform .18s ease !important;
}
button[data-testid="stExpandSidebarButton"]:hover,
[data-testid="stSidebarCollapsedControl"] button:hover,
[data-testid="collapsedControl"] button:hover {
    background: #FF5A1F !important;
    border-color: #FF5A1F !important;
    color: #FFFFFF !important;
    transform: translateY(-1px);
}
button[data-testid="stExpandSidebarButton"] span,
button[data-testid="stExpandSidebarButton"] svg,
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="collapsedControl"] svg {
    color: inherit !important;
    fill: currentColor !important;
    font-size: 1.35rem !important;
    width: 22px !important;
    height: 22px !important;
}
/* Page frame: single source of truth for outer margins on every page. */
[data-testid="stMainBlockContainer"],
div.block-container {
    padding-top: 1.0rem !important;
    padding-bottom: 1.75rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
    max-width: 1520px;
}
.stApp:has(button[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"]) [data-testid="stMainBlockContainer"],
.stApp:has(button[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"]) div.block-container {
    padding-top: 1.25rem !important;
}
@media (max-width: 768px) {
    [data-testid="stMainBlockContainer"],
    div.block-container {
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
    }
    .stApp:has(button[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"]) [data-testid="stMainBlockContainer"],
    .stApp:has(button[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"]) div.block-container {
        padding-top: 1.25rem !important;
    }
}
/* Collapse vertical flex gaps caused by hidden <style>-only markdown blocks */
.stApp [data-testid="stMainBlockContainer"] div[data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] > [data-testid="stMarkdownContainer"] > style:only-child) {
    display: none !important;
    margin: 0 !important;
    padding: 0 !important;
}
/* Hide Streamlit toolbar actions (GitHub/Fork/Share/Deploy), menus & branding badges
   while keeping [data-testid="stExpandSidebarButton"] and [data-testid="stStatusWidget"] intact. */
[data-testid="stToolbarActions"],
[data-testid="stHeaderActionElements"],
[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"],
[data-testid="stDecoration"],
[data-testid="manage-app-button"],
[class*="viewerBadge_container"],
[class*="viewerBadge_link"],
[class*="_profileContainer_"],
[class*="_profilePreview_"],
footer,
#MainMenu {
    display: none !important;
    visibility: hidden !important;
}

h1, h2, h3, h4 {
    color: #141414 !important;
    font-weight: 800 !important;
    letter-spacing: -.5px;
}
h3 { margin-top: .25rem !important; }
[data-testid="stCaptionContainer"], .stCaption { color: #8A8A8E !important; }

/* ---------- Hero Banner ---------- */
.hero {
    background:
        radial-gradient(circle at 92% 12%, rgba(255,90,31,.45), transparent 38%),
        radial-gradient(circle at 78% 105%, rgba(212,242,94,.30), transparent 42%),
        #141414;
    border-radius: 26px;
    padding: 1.75rem 2rem;
    color: #FFFFFF;
    margin-bottom: 0.95rem;
}
.hero.hero-lg {
    border-radius: 28px;
    padding: 2.25rem 2.2rem;
    margin-bottom: 1.25rem;
}
.hero .badge {
    display: inline-flex;
    align-items: center;
    gap: .42rem;
    background: #D4F25E;
    color: #141414 !important;
    padding: .32rem .95rem;
    border-radius: 999px;
    font-size: .78rem;
    font-weight: 700;
    letter-spacing: .35px;
    margin-bottom: 1rem;
}
.hero h1 {
    color: #FFFFFF !important;
    font-size: 2.55rem;
    font-weight: 800 !important;
    letter-spacing: -1px;
    margin: 0 0 .55rem 0;
    line-height: 1.1;
    padding: 0;
}
.hero.hero-lg h1 {
    font-size: 3.2rem;
    margin-bottom: .7rem;
}
.hero h1 span { color: #D4F25E; }
.hero p {
    color: rgba(255,255,255,.74) !important;
    font-size: 1.04rem;
    max-width: 760px;
    margin: 0;
    line-height: 1.65;
}
.hero.hero-lg p { font-size: 1.1rem; max-width: 720px; line-height: 1.7; }

/* ---------- Section & Card Headers ---------- */
.section-title {
    font-size: 1.55rem;
    font-weight: 800;
    color: #141414;
    letter-spacing: -.45px;
    margin: .3rem 0 .2rem 0;
}
.section-title.section-title-lg { font-size: 2rem; letter-spacing: -.5px; }
.section-sub { color: #8A8A8E; font-size: 1.02rem; margin-bottom: 1.2rem; }

.fw-section-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    gap: 1rem;
    margin: 1.15rem 0 .7rem 0;
    flex-wrap: wrap;
}
.fw-section-head h2 {
    margin: 0 !important;
    padding: 0 !important;
    font-size: 1.4rem !important;
    font-weight: 800 !important;
    color: #141414 !important;
    letter-spacing: -.4px;
    line-height: 1.2;
}
.fw-section-meta {
    font-size: .84rem;
    color: #8A8A8E;
    font-weight: 500;
}

.fw-card-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    margin-bottom: .75rem;
}
.fw-card-title {
    font-size: 1.22rem;
    font-weight: 800;
    color: #141414;
    letter-spacing: -.35px;
    line-height: 1.25;
    margin: 0;
}
.fw-card-sub {
    font-size: .86rem;
    color: #8A8A8E;
    margin-top: .22rem;
    line-height: 1.45;
}
.fw-pill {
    display: inline-flex;
    align-items: center;
    padding: .28rem .78rem;
    border-radius: 999px;
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .5px;
    text-transform: uppercase;
    white-space: nowrap;
    flex-shrink: 0;
}
.fw-pill-neutral { background: #F4F4F4; color: #2B2B2B; border: 1px solid #E3E3E3; }
.fw-pill-lime    { background: #E9F7A5; color: #141414; border: 1px solid #D4F25E; }
.fw-pill-orange  { background: #FFD6C4; color: #B83200; border: 1px solid #FFB396; }
.fw-pill-ink     { background: #141414; color: #D4F25E; border: 1px solid #141414; }

/* ---------- Insight Sub-Cards (Macro / Weather notes) ---------- */
.fw-subcard {
    background: #F9F9F9;
    border: 1px solid #E6E6E6;
    border-left: 4px solid var(--accent, #141414);
    border-radius: 16px;
    padding: .95rem 1.1rem;
    margin-bottom: .7rem;
    height: 100%;
    box-sizing: border-box;
}
.fw-subcard-meta {
    font-size: .76rem;
    font-weight: 700;
    color: #8A8A8E;
    text-transform: uppercase;
    letter-spacing: .4px;
    margin-bottom: .3rem;
}
.fw-subcard-title {
    font-size: .98rem;
    font-weight: 800;
    color: #141414;
    margin-bottom: .3rem;
    line-height: 1.3;
}
.fw-subcard-body {
    font-size: .86rem;
    color: #525252;
    line-height: 1.55;
}

/* ---------- Cards (st.container(key="fw_card_...") & bordered wrappers) ---------- */
[class*="st-key-fw_card_"] {
    background: #FFFFFF !important;
    border: 1px solid #DCDCDC !important;
    border-radius: 24px !important;
    padding: 1.35rem 1.5rem !important;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.03) !important;
    margin-bottom: .85rem !important;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #FFFFFF !important;
    border: 1px solid #DCDCDC !important;
    border-radius: 24px !important;
    padding: 1.25rem 1.45rem !important;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.03) !important;
}

/* ---------- KPI Cards ---------- */
.kpi {
    height: 132px;
    box-sizing: border-box;
    background: #FFFFFF;
    border: 1px solid #DCDCDC;
    border-radius: 24px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 1.1rem;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.03);
    display: flex;
    flex-direction: column;
    justify-content: center;
    gap: .22rem;
}
.kpi-label {
    font-size: .85rem;
    font-weight: 600;
    color: #6B6B6B;
    display: flex;
    align-items: center;
    gap: .5rem;
}
.kpi-label span:last-child {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.kpi-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    flex-shrink: 0;
    display: inline-block;
}
.kpi-value {
    font-size: 1.72rem;
    font-weight: 800;
    color: #141414;
    line-height: 1.2;
    letter-spacing: -.5px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.kpi-sub {
    font-size: .8rem;
    color: #8A8A8E;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

/* ---------- Inline Streamlit Metrics ---------- */
div[data-testid="stMetric"] {
    background: #F9F9F9;
    border: 1px solid #E6E6E6;
    border-radius: 18px;
    padding: .75rem 1rem;
}
div[data-testid="stMetricLabel"] p {
    color: #6B6B6B !important;
    font-size: .84rem !important;
    font-weight: 600 !important;
}
div[data-testid="stMetricValue"] {
    color: #141414 !important;
    font-weight: 800 !important;
    letter-spacing: -.4px;
}
div[data-testid="stMetricDelta"] { color: #8A8A8E !important; font-size: .8rem !important; }

/* ---------- Alerts (st.info / st.warning / st.success) ---------- */
div[data-testid="stAlert"] { border-radius: 18px !important; }
div[data-testid="stAlertContainer"] {
    border-radius: 18px !important;
    border: 1px solid #D4F25E !important;
    background: #E9F7A5 !important;
}
div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]),
div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {
    background: #FFD6C4 !important;
    border: 1px solid #FF5A1F !important;
}
div[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {
    background: #E9F7A5 !important;
    border: 1px solid #141414 !important;
}
div[data-testid="stAlert"] * { color: #141414 !important; }

/* ---------- Buttons ---------- */
div[data-testid="stDownloadButton"] button {
    background: #141414 !important;
    border: 1px solid #141414 !important;
    border-radius: 999px !important;
    padding: .68rem 1.25rem !important;
    transition: background .2s ease, border-color .2s ease;
}
div[data-testid="stDownloadButton"] button * { color: #D4F25E !important; font-weight: 700 !important; }
div[data-testid="stDownloadButton"] button:hover {
    background: #FF5A1F !important;
    border-color: #FF5A1F !important;
}
div[data-testid="stDownloadButton"] button:hover * { color: #FFFFFF !important; }

div.stButton > button {
    background: #FFFFFF;
    border: 1px solid #DCDCDC;
    border-radius: 999px;
    padding: .55rem 1.1rem;
    transition: background .2s ease, border-color .2s ease;
}
div.stButton > button * { color: #141414 !important; font-weight: 600; }
div.stButton > button:hover {
    background: #D4F25E;
    border-color: #D4F25E;
}

div.stButton > button[kind="primary"] {
    background: #141414 !important;
    border: 1px solid #141414 !important;
}
div.stButton > button[kind="primary"] * { color: #D4F25E !important; font-weight: 700 !important; }
div.stButton > button[kind="primary"]:hover {
    background: #FF5A1F !important;
    border-color: #FF5A1F !important;
}
div.stButton > button[kind="primary"]:hover * { color: #FFFFFF !important; }

.st-key-reset_filters div.stButton > button,
.st-key-reset_filters button {
    background: #141414 !important;
    border: 1px solid #141414 !important;
    border-radius: 999px !important;
    padding: .68rem 1.25rem !important;
    transition: background .2s ease, border-color .2s ease;
}
.st-key-reset_filters div.stButton > button *,
.st-key-reset_filters button * { color: #D4F25E !important; font-weight: 700 !important; }
.st-key-reset_filters div.stButton > button:hover,
.st-key-reset_filters button:hover {
    background: #FF5A1F !important;
    border-color: #FF5A1F !important;
}
.st-key-reset_filters div.stButton > button:hover *,
.st-key-reset_filters button:hover * { color: #FFFFFF !important; }

/* ---------- Segmented Controls (st.segmented_control) ---------- */
div[data-testid="stButtonGroup"] {
    background: #F4F4F4;
    border: 1px solid #E3E3E3;
    border-radius: 999px;
    padding: 3px;
}
div[data-testid="stButtonGroup"] button {
    border-radius: 999px !important;
    border: none !important;
    font-size: .82rem !important;
    font-weight: 600 !important;
    color: #2B2B2B !important;
    transition: background .18s ease, color .18s ease;
}
div[data-testid="stButtonGroup"] button[aria-checked="true"],
div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] {
    background: #141414 !important;
    color: #D4F25E !important;
    font-weight: 700 !important;
}
div[data-testid="stButtonGroup"] button[aria-checked="true"] *,
div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] * {
    color: #D4F25E !important;
}

/* ---------- Inputs, Selects & Multiselect Tags ---------- */
div[data-baseweb="select"] > div,
div[data-testid="stNumberInput"] div[data-baseweb="input"] {
    border-radius: 14px !important;
    background: #F4F4F4 !important;
    border: 1px solid #DCDCDC !important;
    color: #141414 !important;
}
div[data-baseweb="select"] > div:focus-within,
div[data-testid="stNumberInput"] div[data-baseweb="input"]:focus-within {
    border-color: #141414 !important;
    box-shadow: 0 0 0 1px #141414 !important;
}
div[data-baseweb="tag"] {
    background: #141414 !important;
    color: #D4F25E !important;
    border-radius: 999px !important;
}
div[data-baseweb="tag"] span, div[data-baseweb="tag"] svg { color: #D4F25E !important; }
div[data-testid="stWidgetLabel"] p {
    font-weight: 600 !important;
    color: #141414 !important;
    font-size: .86rem !important;
}

/* ---------- Expander & DataFrames ---------- */
div[data-testid="stExpander"] {
    background: #FFFFFF;
    border: 1px solid #DCDCDC !important;
    border-radius: 20px !important;
    overflow: hidden;
    margin-top: .85rem;
}
div[data-testid="stExpander"] summary {
    font-weight: 700 !important;
    color: #141414 !important;
}
div[data-testid="stDataFrame"] {
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid #EAEAEA;
}

/* ---------- Chat Messages & Input (Explicit Light Contrast) ---------- */
div[data-testid="stChatMessage"] {
    background: #FFFFFF !important;
    border: 1px solid #DCDCDC !important;
    border-radius: 20px !important;
    padding: 0.9rem 1.15rem !important;
    margin-bottom: 0.65rem !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03) !important;
}
div[data-testid="stChatMessage"] *,
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h1,
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h2,
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h3,
div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong {
    color: #141414 !important;
}
div[data-testid="stChatMessage"] [data-testid="stCaptionContainer"],
div[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] * {
    color: #6B6B6B !important;
    font-size: 0.78rem !important;
}
div[data-testid="stBottom"],
div[data-testid="stBottom"] > div {
    background: #F4F4F4 !important;
}
div[data-testid="stChatInput"] {
    background: #FFFFFF !important;
    border: 1.5px solid #141414 !important;
    border-radius: 18px !important;
    box-shadow: 0 4px 16px rgba(20, 20, 20, 0.06) !important;
}
div[data-testid="stChatInput"] textarea {
    color: #141414 !important;
    caret-color: #141414 !important;
}
div[data-testid="stChatInput"] textarea::placeholder {
    color: #8A8A8E !important;
    opacity: 1 !important;
}
div[data-testid="stChatInput"] button {
    background: #141414 !important;
    color: #D4F25E !important;
    border-radius: 12px !important;
}
div[data-testid="stChatInput"] button:hover {
    background: #FF5A1F !important;
    color: #FFFFFF !important;
}

/* ---------- Footer ---------- */
.footer-note {
    text-align: center;
    color: #8A8A8E;
    font-size: .85rem;
    padding: 0.9rem 0 0.4rem 0;
}

/* ---------- KPI & Metric 2-Column Mobile Grid (<= 768px) ---------- */
@media (max-width: 768px) {
    div[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .kpi) {
        display: grid !important;
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
        grid-auto-rows: auto !important;
        column-gap: 10px !important;
        row-gap: 12px !important;
        align-items: stretch !important;
        width: 100% !important;
        margin-bottom: 0.75rem !important;
    }
    div[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .kpi) > [data-testid="stColumn"] {
        width: 100% !important;
        min-width: 0 !important;
        flex: none !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    div[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .kpi) [data-testid="stLayoutWrapper"],
    div[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .kpi) [data-testid="stVerticalBlock"],
    div[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .kpi) [data-testid="stElementContainer"],
    div[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .kpi) [data-testid="stMarkdown"],
    div[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .kpi) [data-testid="stMarkdownContainer"] {
        margin: 0 !important;
        padding: 0 !important;
        gap: 0 !important;
    }
    div[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .kpi) > [data-testid="stColumn"]:last-child:nth-child(odd) {
        grid-column: 1 / -1 !important;
    }
    .kpi {
        height: 112px !important;
        min-height: 112px !important;
        border-radius: 16px;
        padding: 12px 10px !important;
        margin-bottom: 0 !important;
        justify-content: space-between;
        gap: 0.2rem;
    }
    .kpi-label {
        font-size: 0.78rem !important;
        line-height: 1.25;
        align-items: flex-start;
        gap: 0.35rem;
    }
    .kpi-label .kpi-dot {
        margin-top: 0.28rem;
        width: 8px;
        height: 8px;
    }
    .kpi-label span:last-child {
        white-space: normal !important;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
    }
    .kpi-value {
        font-size: clamp(1.06rem, 4.2vw, 1.24rem) !important;
        line-height: 1.2;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .kpi-sub {
        font-size: 0.71rem !important;
        line-height: 1.28;
        white-space: normal !important;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    div[data-testid="stMetric"] {
        border-radius: 16px;
        padding: 12px 10px !important;
    }
    div[data-testid="stMetricLabel"] p { font-size: 0.8rem !important; }
    div[data-testid="stMetricValue"] { font-size: 1.25rem !important; }
}

/* ---------- Mobile Responsive Layout (~412px & <= 640px) ---------- */
@media (max-width: 640px) {
    [data-testid="stMainBlockContainer"],
    div.block-container {
        padding-bottom: 1.1rem !important;
        padding-left: 0.65rem !important;
        padding-right: 0.65rem !important;
    }
    div[data-testid="stHorizontalBlock"] {
        gap: 0.55rem !important;
    }
    .hero, .hero.hero-lg {
        border-radius: 18px;
        padding: 1.1rem 1rem;
        margin-bottom: 0.7rem;
    }
    .hero .badge {
        font-size: 0.7rem;
        padding: 0.24rem 0.7rem;
        margin-bottom: 0.55rem;
    }
    .hero h1 {
        font-size: 1.52rem;
        line-height: 1.18;
        letter-spacing: -0.5px;
        margin-bottom: 0.4rem;
    }
    .hero.hero-lg h1 {
        font-size: 1.72rem;
        line-height: 1.15;
        margin-bottom: 0.45rem;
    }
    .hero p, .hero.hero-lg p {
        font-size: 0.88rem;
        line-height: 1.5;
    }
    .section-title { font-size: 1.2rem; }
    .section-title.section-title-lg { font-size: 1.36rem; }
    .section-sub { font-size: 0.88rem; margin-bottom: 0.75rem; }
    .fw-section-head {
        gap: 0.35rem;
        margin: 0.75rem 0 0.5rem 0;
    }
    .fw-section-head h2 { font-size: 1.12rem !important; }
    .fw-card-head {
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 0.55rem;
    }
    .fw-card-title { font-size: 1.04rem; }
    .fw-card-sub { font-size: 0.8rem; }
    .fw-pill { font-size: 0.66rem; padding: 0.22rem 0.6rem; }

    [class*="st-key-fw_card_"] {
        border-radius: 18px !important;
        padding: 0.9rem 0.95rem !important;
        margin-bottom: 0.65rem !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 18px !important;
        padding: 0.85rem 0.95rem !important;
    }
    .fw-subcard {
        border-radius: 14px;
        padding: 0.75rem 0.85rem;
        margin-bottom: 0.5rem;
    }

    div.stButton > button,
    div[data-testid="stDownloadButton"] button {
        padding: 0.46rem 0.85rem !important;
        font-size: 0.84rem !important;
    }
    div[data-testid="stButtonGroup"] {
        flex-wrap: wrap;
        border-radius: 16px;
    }
    div[data-testid="stButtonGroup"] button {
        font-size: 0.76rem !important;
        padding: 0.3rem 0.6rem !important;
    }
    div[data-testid="stChatMessage"] {
        border-radius: 16px !important;
        padding: 0.72rem 0.85rem !important;
    }
    div[data-testid="stChatInput"] { border-radius: 14px !important; }
    .js-plotly-plot, .plotly, div[data-testid="stDataFrame"] {
        max-width: 100% !important;
        overflow-x: auto !important;
    }
}

.js-plotly-plot,
.js-plotly-plot .plotly,
.js-plotly-plot svg.main-svg,
.js-plotly-plot .nsewdrag {
    touch-action: pan-y !important;
}
.stSelectbox .react-aria-ComboBox > div,
[data-testid="stSelectbox"] [role="group"] {
    background: #E5E5E5 !important;
    border: 1px solid #DCDCDC !important;
    border-radius: 14px !important;
}
.stSelectbox input[role="combobox"] {
    background: transparent !important;
}
</style>
"""

RTL_CSS = """
<style>
[data-testid="stMainBlockContainer"],
div.block-container,
.hero,
.kpi,
.fw-section-head,
.fw-card-head,
.fw-subcard,
div[data-testid="stAlert"],
div[data-testid="stExpander"],
div[data-testid="stChatMessage"],
div[data-testid="stChatInput"],
div[data-testid="stCaptionContainer"],
div[data-testid="stWidgetLabel"],
div[data-testid="stMetric"] {
    direction: rtl;
    text-align: right;
}
[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"],
[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] p,
[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] ul,
[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] ol,
[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] li,
[class*="st-key-card_"] .m-top,
[class*="st-key-card_"] .m-title,
[class*="st-key-card_"] .m-desc,
.st-key-fw_card_ai_cta .m-title,
.st-key-fw_card_ai_cta .m-desc,
.section-title,
.section-sub,
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"],
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] p,
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] ul,
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] ol,
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] li {
    direction: rtl !important;
    text-align: right !important;
}
[class*="st-key-card_"] [data-testid="stElementContainer"],
[class*="st-key-card_"] [data-testid="stMarkdownContainer"],
[class*="st-key-card_"] .m-title,
[class*="st-key-card_"] .m-desc,
.section-title,
.section-sub {
    width: 100% !important;
}
[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] ul,
[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] ol,
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] ul,
div[data-testid="stExpander"] [data-testid="stMarkdownContainer"] ol {
    padding-left: 0 !important;
    padding-right: 1.4rem !important;
}
div[data-baseweb="select"],
[data-testid="stSelectbox"],
[data-testid="stSelectbox"] input,
[data-testid="stSelectbox"] span {
    direction: rtl !important;
    text-align: right !important;
}
[data-testid="stMainBlockContainer"] [data-testid="stMarkdownContainer"] .footer-note,
.footer-note {
    text-align: center !important;
}
.hero p { margin-left: auto; margin-right: 0; }
.fw-subcard {
    border-left: 1px solid #E6E6E6 !important;
    border-right: 4px solid var(--accent, #141414) !important;
}
[class*="st-key-card_"] a[data-testid="stPageLink-NavLink"]::after {
    content: "←" !important;
}
.js-plotly-plot, .plotly {
    direction: ltr !important;
}
</style>
"""


def _strip_style_tags(css: str) -> str:
    return css.replace("<style>", "").replace("</style>", "").strip()


def apply_theme(extra_css: str = "", rtl: bool | None = None) -> None:
    """Inject the shared FoodWise CSS (and automatic RTL styling when AR is active)."""
    if rtl is None:
        rtl = st.session_state.get("fw_lang", "AR") == "AR"
    chunks = [_strip_style_tags(THEME_CSS)]
    if rtl:
        chunks.append(_strip_style_tags(RTL_CSS))
    if extra_css:
        chunks.append(_strip_style_tags(extra_css))
    st.markdown("<style>\n" + "\n".join(chunks) + "\n</style>", unsafe_allow_html=True)


def hero(badge: str, title: str, subtitle: str, large: bool = False) -> None:
    """Dark hero banner. Wrap one word of `title` in <span> to highlight it in lime."""
    cls = "hero hero-lg" if large else "hero"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="badge">{badge}</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_header(
    badge: str,
    title: str,
    subtitle: str,
    export_label: str | None = None,
    export_data: bytes | None = None,
    export_filename: str | None = None,
) -> None:
    """Render the consistent page hero header paired with an optional pill export button."""
    if export_label and export_data is not None and export_filename:
        hdr_left, hdr_right = st.columns([5, 1.3], vertical_alignment="center")
        with hdr_left:
            hero(badge, title, subtitle)
        with hdr_right:
            st.download_button(
                label=export_label,
                icon=":material/download:",
                data=export_data,
                file_name=export_filename,
                mime="text/csv",
                width="stretch",
            )
    else:
        hero(badge, title, subtitle)


def card(key: str):
    """Return a white rounded FoodWise card container styled via st-key-fw_card_*."""
    return st.container(key=f"fw_card_{key}")


def section_header(title: str, meta: str | None = None) -> None:
    """Render a consistent bold section heading with optional right-aligned metadata."""
    meta_html = f'<span class="fw-section-meta">{html.escape(meta)}</span>' if meta else ""
    st.markdown(
        f'<div class="fw-section-head"><h2>{html.escape(title)}</h2>{meta_html}</div>',
        unsafe_allow_html=True,
    )


def card_header(
    title: str,
    subtitle: str | None = None,
    badge: str | None = None,
    badge_variant: str = "neutral",
) -> None:
    """Render a consistent card title, optional subtitle, and optional pill badge."""
    sub_html = f'<div class="fw-card-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    badge_html = (
        f'<span class="fw-pill fw-pill-{badge_variant}">{html.escape(badge)}</span>'
        if badge
        else ""
    )
    st.markdown(
        f"""
        <div class="fw-card-head">
            <div>
                <div class="fw-card-title">{html.escape(title)}</div>
                {sub_html}
            </div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def insight_card(meta: str, title: str, body: str, accent: str = INK) -> None:
    """Render a clean sub-card for macro highlights and weather observations."""
    st.markdown(
        f"""
        <div class="fw-subcard" style="--accent:{accent}">
            <div class="fw-subcard-meta">{html.escape(meta)}</div>
            <div class="fw-subcard-title">{html.escape(title)}</div>
            <div class="fw-subcard-body">{html.escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi(col, label: str, value, sub: str, dot: str = INK, help: str | None = None) -> None:
    """White KPI card with a colored dot (same style as the main Dashboard)."""
    tip = f' title="{html.escape(help)}"' if help else ""
    safe_sub = html.escape(str(sub))
    safe_label = html.escape(str(label))
    safe_val = html.escape(str(value))
    col.markdown(
        f"""
        <div class="kpi"{tip}>
            <div class="kpi-label"><span class="kpi-dot" style="background:{dot}"></span><span>{safe_label}</span></div>
            <div class="kpi-value">{safe_val}</div>
            <div class="kpi-sub" title="{safe_sub}">{safe_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_chart(
    fig: go.Figure,
    height: int | None = None,
    show_legend: bool | None = None,
) -> go.Figure:
    """Apply the unified FoodWise white-card Plotly styling to any figure."""
    layout_kwargs: dict = dict(
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font=dict(color=INK, size=12),
        hoverlabel=dict(bgcolor=INK, font=dict(color=WHITE)),
        dragmode=False,
    )
    if height is not None:
        layout_kwargs["height"] = height
    if show_legend is not None:
        layout_kwargs["showlegend"] = show_legend
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        fixedrange=True,
        tickfont=dict(color=GREY_LABEL, size=11),
        title_font=dict(color=INK, size=12),
    )
    fig.update_yaxes(
        fixedrange=True,
        gridcolor="#EAEAEA",
        tickfont=dict(color=GREY_LABEL, size=11),
        title_font=dict(color=INK, size=12),
    )
    return fig


def footer(text: str | None = None) -> None:
    """Render the shared page footer."""
    if text is None:
        is_ar_active = st.session_state.get("fw_lang", "AR") == "AR"
        text = (
            "فود وايز مصر • منصة ذكاء أسعار الغذاء"
            if is_ar_active
            else "FoodWise Egypt • Food Price Intelligence Platform"
        )
    st.markdown(f'<div class="footer-note">{html.escape(text)}</div>', unsafe_allow_html=True)
