"""Main legal research workspace page."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from src.ui.components import (
    render_chat,
    render_evidence_panel,
    render_page_header,
    render_pdf_viewer,
)
from src.ui.state import latest_evidence_message, process_question
from src.ui.styles import render_html


def render_suggestions(runtime: dict[str, Any]) -> None:
    """Render up to four starter question cards generated from the active document."""
    suggestions = runtime.get("suggestions", [])
    if not suggestions:
        return

    st.markdown('<div class="section-title">Suggested questions</div>', unsafe_allow_html=True)
    render_html(
        """
        <div class="section-caption">
            Click any starter question below, or type your own above.
        </div>
        """
    )
    st.write("")

    columns = st.columns(2, gap="medium")
    for index, suggestion in enumerate(suggestions[:4]):
        with columns[index % 2]:
            render_html(
                f"""
                <div class="suggestion-card">
                    <div class="suggestion-category">{html.escape(suggestion.get('category', 'EXPLORE'))}</div>
                    <div style="color:#354257;font-size:11px;font-weight:700;line-height:1.55;">
                        {html.escape(suggestion.get('question', ''))}
                    </div>
                    <div class="suggestion-desc">
                        Click below to ask this question.
                    </div>
                </div>
                """
            )
            if st.button(
                "Ask this question ↗",
                key=f"suggestion_button_{index}_{runtime['file_digest'][:8]}",
                use_container_width=True,
            ):
                st.session_state.queued_prompt = suggestion.get("question", "")
                st.rerun()


def render_workspace() -> None:
    """Render the interactive question composer, scrollable conversation, and evidence library."""
    render_page_header(
        "LEGAL RESEARCH WORKSPACE",
        "Document intelligence, with evidence.",
        "Ask questions in plain language and check the exact document pages behind every answer.",
    )

    runtime = st.session_state.get("runtime")
    if not runtime:
        render_html(
            """
            <div class="empty-state" style="margin-top:24px">
                <div class="empty-title">Your research workspace is ready</div>
                <div class="empty-copy">
                    Pick the sample case or upload your own PDF from the left menu.<br>
                    Your file will load automatically before you start asking questions.
                </div>
            </div>
            """
        )
        return

    queued_prompt = st.session_state.get("queued_prompt")
    if queued_prompt:
        st.session_state.queued_prompt = None
        process_question(str(queued_prompt))
        st.rerun()

    with st.container(border=True):
        st.markdown('<div class="composer-heading">Ask your document</div>', unsafe_allow_html=True)

        with st.form("lexiscope_question_form", clear_on_submit=True, enter_to_submit=True, border=False):
            question_col, submit_col = st.columns([0.85, 0.15], gap="small")

            with question_col:
                question = st.text_input(
                    "Research question",
                    placeholder="Ask anything about this document and press Enter…",
                    label_visibility="collapsed",
                    key="lexiscope_question_input",
                )

            with submit_col:
                submitted = st.form_submit_button("Get answer →", type="primary", use_container_width=True)

    if submitted:
        if question and question.strip():
            process_question(question.strip())
            st.rerun()
        else:
            st.warning("Type a question before clicking Get answer.")

    if not st.session_state.messages:
        render_suggestions(runtime)
        st.write("")

    left, right = st.columns([1.16, 0.96], gap="large")

    with left:
        st.markdown('<div class="section-title">Research conversation</div>', unsafe_allow_html=True)
        render_html(
            """
            <div class="section-caption">
                Your questions and answers, showing whether each came from the PDF or the web.
            </div>
            """
        )

        if st.session_state.messages:
            with st.container(height=480, border=True, key="research_conversation_scroll", autoscroll=True):
                render_chat(st.session_state.messages)
        else:
            render_html(
                """
                <div class="empty-state" style="margin-top:13px;padding:25px 18px">
                    <div class="empty-title">Your conversation starts here</div>
                    <div class="empty-copy">
                        Pick a suggested question above or type your own.
                        Answers and source badges will appear here.
                    </div>
                </div>
                """
            )

    with right:
        render_evidence_panel(latest_evidence_message())

    if st.session_state.get("selected_pdf_page"):
        render_pdf_viewer(runtime["pdf_path"], st.session_state.selected_pdf_page)
