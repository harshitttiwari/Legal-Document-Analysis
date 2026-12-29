"""Design system assets, CSS injection, and CommonMark-safe HTML rendering helpers."""

from __future__ import annotations

import streamlit as st

LOGO_SVG = """
<svg viewBox="0 0 52 52" role="img"
     aria-label="LexiScope logo"
     xmlns="http://www.w3.org/2000/svg">

  <rect x="1" y="1" width="50" height="50"
        rx="14" fill="#F4EFE4"/>

  <path d="M15 10.5h13l8 8v16.8A3.7 3.7 0 0 1 32.3 39H15a3.7 3.7 0 0 1-3.7-3.7V14.2a3.7 3.7 0 0 1 3.7-3.7Z"
        fill="none"
        stroke="#26364B"
        stroke-width="1.8"
        stroke-linejoin="round"/>

  <path d="M28 10.8v7.8h7.8M17.5 24h9M17.5 28.5h7"
        fill="none"
        stroke="#A88B55"
        stroke-width="1.8"
        stroke-linecap="round"/>

  <circle cx="34.5" cy="34.5" r="7.1"
          fill="#17243A"
          stroke="#F4EFE4"
          stroke-width="1.5"/>

  <path d="m39.7 39.7 4.2 4.2"
        stroke="#A88B55"
        stroke-width="2.5"
        stroke-linecap="round"/>

  <circle cx="34.5" cy="34.5" r="3.2"
          fill="none"
          stroke="#F4EFE4"
          stroke-width="1.3"/>
</svg>
"""

CUSTOM_CSS = r"""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  --navy: #17243A;
  --ink: #202C3D;
  --paper: #F7F6F2;
  --line: #E7E4DD;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--paper);
    color: var(--ink);
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    right: 1rem;
}

.block-container {
    max-width: 1660px;
    padding-top: 2.1rem;
    padding-bottom: 3rem;
}

/* =====================================================
   SIDEBAR
===================================================== */

[data-testid="stSidebar"] {
    background: var(--navy);
    border-right: 1px solid rgba(255,255,255,.07);
}

[data-testid="stSidebar"] > div:first-child,
[data-testid="stSidebarContent"] {
    padding-top: 0.2rem !important;
}

[data-testid="stSidebarHeader"] {
    height: auto !important;
    min-height: 0 !important;
    padding: 0.45rem 0.9rem 0.15rem !important;
    margin-bottom: 0 !important;
}

[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapseButton"] svg {
    color: #AEB9C9 !important;
}

[data-testid="stSidebarUserContent"] {
    padding-top: 0.15rem !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #E8ECF2;
}

[data-testid="stSidebar"] .stCaption,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] small {
    color: #AEB9C9 !important;
}

.sidebar-pending {
    color: #D5DFEC;
    font-size: 11px;
    line-height: 1.45;
    margin: 6px 0 8px;
    overflow-wrap: anywhere;
}

.sidebar-pending-badge {
    display: inline-block;
    margin-top: 4px;
    padding: 2px 7px;
    border-radius: 99px;
    background: rgba(168,139,85,.22);
    border: 1px solid rgba(210,190,150,.38);
    color: #E7D4AD;
    font-size: 9px;
    font-weight: 700;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    background: rgba(255,255,255,.055);
    border: 1px dashed rgba(226,214,187,.42);
    border-radius: 12px;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] small {
    color: #BAC4D2 !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
    background: #FFFFFF !important;
    border-color: #DED9CE !important;
    color: #17243A !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button p,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button span,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p {
    color: #17243A !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:focus,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:active {
    background: #F4EFE4 !important;
    border-color: #B8A477 !important;
    color: #17243A !important;
    box-shadow: none !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover p,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:hover span,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:focus p,
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button:focus span {
    color: #17243A !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploaderFile"],
[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] span,
[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] small,
[data-testid="stSidebar"] [data-testid="stFileUploaderDeleteBtn"] button,
[data-testid="stSidebar"] [data-testid="stFileUploaderDeleteBtn"] button svg {
    color: #E8ECF2 !important;
}

[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"],
[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] svg,
[data-testid="stSidebar"] [data-testid="stTooltipIcon"],
[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg {
    color: #AEB9C9 !important;
    stroke: currentColor !important;
}

[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"]:hover svg,
[data-testid="stSidebar"] [data-testid="stTooltipIcon"]:hover svg {
    color: #FAF8F2 !important;
}

[data-testid="stSidebar"] .stButton > button {
    background: rgba(255,255,255,.07);
    color: #F2F4F7;
    border: 1px solid rgba(255,255,255,.13);
}

[data-testid="stSidebar"] .stButton > button p,
[data-testid="stSidebar"] .stButton > button span {
    color: inherit !important;
}

[data-testid="stSidebar"] .stButton > button:hover,
[data-testid="stSidebar"] .stButton > button:focus,
[data-testid="stSidebar"] .stButton > button:focus-visible,
[data-testid="stSidebar"] .stButton > button:active {
    background: rgba(255,255,255,.13) !important;
    color: #FFFFFF !important;
    border-color: rgba(210,190,150,.55) !important;
    box-shadow: none !important;
    outline: none !important;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
    background: #A88B55 !important;
    border-color: #A88B55 !important;
    color: #17243A !important;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"] p,
[data-testid="stSidebar"] .stButton > button[kind="primary"] span,
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] p,
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] span {
    color: #17243A !important;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover,
[data-testid="stSidebar"] .stButton > button[kind="primary"]:focus,
[data-testid="stSidebar"] .stButton > button[kind="primary"]:focus-visible,
[data-testid="stSidebar"] .stButton > button[kind="primary"]:active,
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"]:hover,
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"]:focus,
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"]:focus-visible,
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"]:active {
    background: #B89B65 !important;
    border-color: #B89B65 !important;
    color: #17243A !important;
    box-shadow: none !important;
    outline: none !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    color: #E8ECF2 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] > div {
    gap: 5px;
}

/* Brand */

.brand-lockup {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 13px 14px;
    margin-bottom: 18px;
    background: linear-gradient(135deg, rgba(255,255,255,.085) 0%, rgba(168,139,85,.14) 100%);
    border: 1px solid rgba(198,173,125,.28);
    border-radius: 14px;
    box-shadow: 0 8px 20px rgba(8,14,26,.22);
}

.brand-mark {
    width: 46px;
    height: 46px;
    flex: 0 0 46px;
}

.brand-mark svg {
    width: 100%;
    height: 100%;
    display: block;
}

.brand-name {
    color: #FAF8F2;
    font: 800 20px 'Manrope', sans-serif;
    letter-spacing: -.8px;
    line-height: 1.1;
}

.brand-name span {
    color: #C6AD7D;
}

.brand-sub {
    color: #AAB6C8;
    font-size: 8px;
    letter-spacing: 1.7px;
    margin-top: 5px;
    text-transform: uppercase;
}

.sidebar-section {
    color: #91A0B5;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin: 20px 0 8px 2px;
}

.sidebar-document {
    background: rgba(255,255,255,.065);
    border: 1px solid rgba(255,255,255,.12);
    border-radius: 12px;
    padding: 11px 12px;
    margin: 4px 0 12px;
}

.sidebar-document-name {
    color: #F5F3ED;
    font-size: 11px;
    font-weight: 700;
    line-height: 1.45;
    overflow-wrap: anywhere;
}

.sidebar-document-meta {
    color: #AAB6C8;
    font-size: 9px;
    margin-top: 5px;
}

/* =====================================================
   PAGE HEADERS
===================================================== */

.eyebrow {
    color: #8A7652;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.8px;
    text-transform: uppercase;
    margin-bottom: 7px;
}

.page-title {
    color: #202C3D;
    font: 800 clamp(27px,2.7vw,37px) 'Manrope', sans-serif;
    letter-spacing: -1.35px;
    line-height: 1.17;
    margin: 0 0 7px;
}

.page-subtitle {
    color: #737E8D;
    font-size: 13px;
    line-height: 1.7;
    max-width: 850px;
}

.section-title {
    color: #27364A;
    font: 750 15px 'Manrope', sans-serif;
    letter-spacing: -.25px;
}

.section-caption {
    color: #8590A0;
    font-size: 10px;
    line-height: 1.6;
}

/* =====================================================
   CARDS AND METRICS
===================================================== */

.surface-card {
    background: #FFF;
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 17px 18px;
    box-shadow: 0 5px 20px rgba(31,42,58,.025);
}

.metric-card {
    background: #FFF;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 15px 16px;
    min-height: 91px;
}

.metric-label {
    color: #7D8795;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.metric-value {
    color: #243248;
    font: 800 27px 'Manrope', sans-serif;
    letter-spacing: -1px;
    margin-top: 5px;
}

.metric-detail {
    color: #9AA2AD;
    font-size: 9px;
    margin-top: 2px;
}

.doc-strip {
    display: flex;
    align-items: center;
    gap: 13px;
    background: #FFF;
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 14px 16px;
}

.pdf-mark {
    width: 40px;
    height: 44px;
    display: grid;
    place-items: center;
    background: #F8EEEA;
    color: #A95042;
    border-radius: 10px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: .4px;
}

.doc-name {
    color: #26364B;
    font-size: 12px;
    font-weight: 800;
    overflow-wrap: anywhere;
}

.doc-meta {
    color: #8791A0;
    font-size: 9px;
    margin-top: 3px;
}

.ready-pill {
    display: inline-flex;
    gap: 7px;
    align-items: center;
    color: #287A5A;
    background: #EAF3EE;
    border: 1px solid #D4E6DA;
    padding: 6px 10px;
    border-radius: 99px;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: .5px;
}

.ready-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #38936E;
}

/* =====================================================
   QUESTION COMPOSER
===================================================== */

.composer-heading {
    color: #2B394D;
    font: 800 11px 'Manrope', sans-serif;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 7px;
}

[data-testid="stTextInputRootElement"] {
    border: 1px solid #E5E1D8 !important;
    border-radius: 11px !important;
    background: #FFF !important;
    box-shadow: none !important;
    min-height: 48px !important;
}

[data-testid="stTextInputRootElement"]:focus-within {
    border-color: #B69B68 !important;
    box-shadow: 0 0 0 1px #B69B68 !important;
}

[data-testid="stTextInputField"],
[data-testid="stTextInputField"]:focus,
[data-testid="stTextInputField"]:focus-visible {
    font-size: 13px !important;
    line-height: 1.5 !important;
    padding: 11px 14px !important;
    color: var(--ink) !important;
    background: transparent !important;
    border: 0 !important;
    box-shadow: none !important;
    outline: none !important;
}

[data-testid="InputInstructions"] {
    color: #8A94A2 !important;
    font-size: 9px !important;
}

/* =====================================================
   SUGGESTED QUESTIONS
===================================================== */

.suggestion-card {
    background: #FFF;
    border: 1px solid #E6E2D9;
    border-radius: 14px;
    padding: 12px 13px 8px;
    min-height: 115px;
    transition: all .18s ease;
}

.suggestion-category {
    color: #A18758;
    font-size: 8px;
    font-weight: 800;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    margin-bottom: 5px;
}

.suggestion-desc {
    color: #8A94A2;
    font-size: 9px;
    line-height: 1.5;
    margin-top: 4px;
}

.suggestion-card:hover {
    border-color: #CDBB96;
    box-shadow: 0 5px 16px rgba(54,48,34,.045);
}

/* =====================================================
   CONVERSATION
===================================================== */

[data-testid="stChatMessage"] {
    background: #FFF;
    border: 1px solid #E8E4DC;
    border-radius: 15px;
    padding: 13px 15px;
    margin: 10px 0;
    box-shadow: 0 3px 12px rgba(31,42,58,.025);
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
    font-size: 12px;
    line-height: 1.8;
}

.route-chip {
    display: inline-block;
    padding: 4px 8px;
    border-radius: 6px;
    background: #F1EEE7;
    color: #7D6845;
    font-size: 8px;
    font-weight: 800;
    letter-spacing: .8px;
    text-transform: uppercase;
}

.followup-box {
    background: #F4F1E9;
    border: 1px solid #E9E1D0;
    border-radius: 10px;
    padding: 10px 12px;
    color: #6F6043;
    font-size: 10px;
    line-height: 1.6;
}

.empty-state {
    border: 1px dashed #DCD6CA;
    border-radius: 15px;
    padding: 23px 20px;
    text-align: center;
    background: rgba(255,255,255,.55);
}

.empty-title {
    color: #344257;
    font: 750 14px 'Manrope', sans-serif;
    margin-bottom: 5px;
}

.empty-copy {
    color: #8A94A1;
    font-size: 10px;
    line-height: 1.7;
}

/* =====================================================
   EVIDENCE PANEL
===================================================== */

.evidence-shell {
    background: #F0EEE8;
    border: 1px solid #E2DED4;
    border-radius: 17px;
    padding: 14px;
}

.evidence-heading {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 3px;
}

.evidence-title {
    color: #28364A;
    font: 800 13px 'Manrope', sans-serif;
}

.evidence-subtitle {
    color: #8A928F;
    font-size: 9px;
    line-height: 1.55;
    margin-bottom: 12px;
}

.evidence-count {
    background: #E4DED1;
    color: #756344;
    font-size: 8px;
    font-weight: 800;
    padding: 5px 8px;
    border-radius: 99px;
}

.source-card {
    background: #FFF;
    border: 1px solid #E7E3DA;
    border-radius: 12px;
    padding: 12px 12px 10px;
    margin: 9px 0;
    box-shadow: 0 2px 8px rgba(42,46,52,.018);
}

.source-meta {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
}

.source-label {
    color: #35445A;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: .35px;
}

.source-tag {
    color: #6D6049;
    background: #F4F0E7;
    padding: 4px 7px;
    border-radius: 99px;
    font-size: 8px;
    font-weight: 700;
}

.source-preview {
    color: #667181;
    font-size: 10px;
    line-height: 1.72;
    margin-top: 8px;
    overflow-wrap: anywhere;
    white-space: pre-wrap;
}

[data-testid="stExpander"] {
    background: #FFF;
    border: 1px solid #E8E3D9;
    border-radius: 10px;
}

[data-testid="stExpander"] summary {
    color: #6D7887;
    font-size: 10px;
}

/* =====================================================
   BUTTONS
===================================================== */

.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton button {
    border-radius: 9px;
    border: 1px solid #DED9CE;
    background: #FFF;
    color: #435065;
    font-size: 10px;
    font-weight: 700;
    min-height: 2.35rem;
    box-shadow: none !important;
    outline: none !important;
    transition: all .16s ease;
}

.stButton > button:hover,
.stButton > button:focus,
.stButton > button:focus-visible,
.stButton > button:active,
.stDownloadButton button:hover,
.stDownloadButton button:focus,
.stDownloadButton button:focus-visible,
.stDownloadButton button:active {
    border-color: #B8A477 !important;
    color: #775F35 !important;
    background: #FCFAF5 !important;
    box-shadow: none !important;
    outline: none !important;
}

.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"],
.stFormSubmitButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primaryFormSubmit"],
.stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"] {
    background: #26374D !important;
    border-color: #26374D !important;
    color: #FFFFFF !important;
    box-shadow: none !important;
    outline: none !important;
}

.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span,
.stButton > button[data-testid="stBaseButton-primary"] p,
.stButton > button[data-testid="stBaseButton-primary"] span,
.stFormSubmitButton > button[kind="primary"] p,
.stFormSubmitButton > button[kind="primary"] span,
.stFormSubmitButton > button[kind="primaryFormSubmit"] p,
.stFormSubmitButton > button[kind="primaryFormSubmit"] span,
.stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"] p,
.stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"] span {
    color: #FFFFFF !important;
}

.stButton > button[kind="primary"]:hover,
.stButton > button[kind="primary"]:focus,
.stButton > button[kind="primary"]:focus-visible,
.stButton > button[kind="primary"]:active,
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:focus,
.stButton > button[data-testid="stBaseButton-primary"]:focus-visible,
.stButton > button[data-testid="stBaseButton-primary"]:active,
.stFormSubmitButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:focus,
.stFormSubmitButton > button[kind="primary"]:focus-visible,
.stFormSubmitButton > button[kind="primary"]:active,
.stFormSubmitButton > button[kind="primaryFormSubmit"]:hover,
.stFormSubmitButton > button[kind="primaryFormSubmit"]:focus,
.stFormSubmitButton > button[kind="primaryFormSubmit"]:focus-visible,
.stFormSubmitButton > button[kind="primaryFormSubmit"]:active,
.stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
.stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"]:focus,
.stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"]:focus-visible,
.stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"]:active {
    background: #354B66 !important;
    border-color: #354B66 !important;
    color: #FFFFFF !important;
    box-shadow: none !important;
    outline: none !important;
}

.stFormSubmitButton > button {
    min-height: 48px !important;
    height: 48px !important;
    font-size: 11px !important;
}

.stProgress > div > div > div > div {
    background: #A88B55;
}

hr {
    border-color: #E9E5DC;
}

[data-stale="true"] {
    opacity: 1 !important;
}

@media (max-width: 900px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 1.4rem;
    }

    .page-title {
        font-size: 27px;
    }
}

</style>
"""


def inject_styles() -> None:
    """Inject LexiScope stylesheet into the Streamlit page."""
    st.html(CUSTOM_CSS)


def render_html(markup: str) -> None:
    """Render HTML via st.markdown without 4-space CommonMark code-block indentation."""
    cleaned = "\n".join(line.lstrip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)
