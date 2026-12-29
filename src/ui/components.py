"""Reusable UI components for headers, cards, chat messages, evidence library, and PDF preview."""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from src.ui.state import read_pdf_bytes
from src.ui.styles import LOGO_SVG, render_html


def metric_card(label: str, value: str, detail: str = "") -> None:
    """Render a summary metric card."""
    render_html(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value">{html.escape(value)}</div>
            <div class="metric-detail">{html.escape(detail)}</div>
        </div>
        """
    )


def render_page_header(kicker: str, title: str, subtitle: str) -> None:
    """Render consistent editorial page heading."""
    render_html(
        f"""
        <div class="eyebrow">{html.escape(kicker)}</div>
        <div class="page-title">{html.escape(title)}</div>
        <div class="page-subtitle">{html.escape(subtitle)}</div>
        """
    )


def render_document_strip(runtime: dict[str, Any]) -> None:
    """Render active PDF status strip on the Documents page."""
    pages = runtime.get("page_count")
    page_text = f"{pages} pages" if pages else "Page count unavailable"
    render_html(
        f"""
        <div class="doc-strip">
            <div class="pdf-mark">PDF</div>
            <div style="flex:1;min-width:0">
                <div class="doc-name">{html.escape(runtime['display_name'])}</div>
                <div class="doc-meta">{html.escape(page_text)} · Ready for questions</div>
            </div>
            <div class="ready-pill"><span class="ready-dot"></span> READY</div>
        </div>
        """
    )


def render_brand() -> None:
    """Render the LexiScope brand lockup in the sidebar."""
    render_html(
        f"""
        <div class="brand-lockup">
            <div class="brand-mark">{LOGO_SVG}</div>
            <div>
                <div class="brand-name">Lexi<span>Scope</span></div>
                <div class="brand-sub">Legal document intelligence</div>
            </div>
        </div>
        """
    )


def render_chat(messages: list[dict[str, Any]]) -> None:
    """Render the research conversation chat messages."""
    for message in messages:
        role = message.get("role", "assistant")
        avatar = "user" if role == "user" else "assistant"

        with st.chat_message(role, avatar=avatar):
            st.markdown(message.get("content", ""))

            if role == "assistant":
                route = message.get("route")
                if route:
                    route_label = {
                        "Document QA": "Answered from document",
                        "Web search": "Answered from web search",
                        "Document + Web": "Answered from document + web",
                    }.get(route, route)
                    st.markdown(
                        f'<span class="route-chip">{html.escape(route_label)}</span>',
                        unsafe_allow_html=True,
                    )

                resolved = message.get("resolved_query")
                if resolved:
                    st.caption(f"Understood your follow-up as: {resolved}")

                follow_up = message.get("follow_up")
                if follow_up:
                    render_html(
                        f"""
                        <div class="followup-box">
                            <strong>Suggested follow-up</strong><br>
                            {html.escape(follow_up)}
                        </div>
                        """
                    )


def render_pdf_viewer(pdf_path: str, page: int) -> None:
    """Render inline PDF preview scrolled to the cited page."""
    path = Path(pdf_path)
    if not path.exists():
        st.warning("The active PDF is no longer available on disk.")
        return

    st.markdown("---")
    st.markdown(f"**Document preview · Page {page}**")

    if path.stat().st_size > 8 * 1024 * 1024:
        st.info("This PDF is larger than 8 MB. Download it to inspect the cited page in your PDF reader.")
        st.download_button(
            "Download active PDF",
            data=read_pdf_bytes(str(path), path.stat().st_mtime),
            file_name=st.session_state.active_doc_name or path.name,
            mime="application/pdf",
            key="large_pdf_download",
        )
        return

    encoded = base64.b64encode(read_pdf_bytes(str(path), path.stat().st_mtime)).decode("ascii")
    safe_page = max(1, int(page))
    viewer = f"""
    <div style="
        border:1px solid #E5E0D5;
        border-radius:12px;
        overflow:hidden;
        background:#fff;
    ">
      <iframe
        title="PDF page {safe_page}"
        src="data:application/pdf;base64,{encoded}#page={safe_page}&toolbar=1&navpanes=0&view=FitH"
        width="100%"
        height="650"
        style="border:0;display:block">
      </iframe>
    </div>
    """
    components.html(viewer, height=660, scrolling=False)


def render_source_card(
    index: int,
    source: dict[str, Any],
    expandable: bool = True,
) -> None:
    """Render a source card for the Evidence library."""
    page = source.get("page", "N/A")
    section = str(source.get("section", "Document"))
    full_text = str(source.get("content", "")).strip()

    if expandable:
        display_text = (full_text[:440] + ("…" if len(full_text) > 440 else "")) if full_text else ""
    else:
        display_text = full_text or "No passage text was returned."

    render_html(
        f"""
        <div class="source-card">
            <div class="source-meta">
                <div class="source-label">PASSAGE {index:02d} &nbsp;·&nbsp; PAGE {html.escape(str(page))}</div>
                <div class="source-tag">{html.escape(section)}</div>
            </div>
            <div class="source-preview">{html.escape(display_text)}</div>
        </div>
        """
    )

    def _render_view_page_btn() -> None:
        if str(page).isdigit() and st.button(
            f"View page {page} in PDF",
            key=f"source_page_{index}_{page}",
            use_container_width=True,
        ):
            st.session_state.selected_pdf_page = int(page)
            st.rerun()

    if expandable:
        with st.expander(f"Read full passage · Page {page}", expanded=False):
            st.markdown(full_text or "No passage text was returned.")
            _render_view_page_btn()
    else:
        _render_view_page_btn()


def render_evidence_panel(message: dict[str, Any] | None) -> None:
    """Render the right-column Evidence library showing top 2 passages and hiding the rest."""
    route = message.get("route", "") if message else ""
    source_count = len(message.get("sources", [])) if message else 0
    if route == "Document QA":
        count_label = f"Top 2 of {source_count}" if source_count > 2 else f"{source_count} sources"
    elif route == "Document + Web":
        count_label = f"{source_count} sources + Web"
    elif route == "Web search":
        count_label = "Web search"
    else:
        count_label = "Ready"

    render_html(
        f"""
        <div class="evidence-shell">
            <div class="evidence-heading">
                <div class="evidence-title">Evidence library</div>
                <div class="evidence-count">{html.escape(count_label)}</div>
            </div>
            <div class="evidence-subtitle">
                Exact quotes and page numbers from the document supporting the latest answer.
            </div>
        </div>
        """
    )

    if not message:
        render_html(
            """
            <div class="empty-state" style="margin-top:10px;padding:20px 13px">
                <div class="empty-title">Supporting pages appear here</div>
                <div class="empty-copy">
                    Ask a question to see the exact parts of your PDF used to write the answer.
                </div>
            </div>
            """
        )
        return

    if route == "Web search":
        web_context = message.get("web_context", "")
        if web_context:
            with st.expander("View web search details", expanded=True):
                st.markdown(web_context)
        else:
            st.info("This answer was found via web search instead of the document.")
        return

    if route == "Document + Web":
        web_context = message.get("web_context", "")
        if web_context:
            with st.expander("View web search details", expanded=False):
                st.markdown(web_context)

    sources = message.get("sources", []) or []
    if not sources:
        st.info("Answered from the document, with no matching page excerpts returned.")
        return

    for index, source in enumerate(sources[:2], start=1):
        render_source_card(index, source, expandable=True)

    if len(sources) > 2:
        with st.expander(f"Show {len(sources) - 2} more passages", expanded=False):
            for index, source in enumerate(sources[2:], start=3):
                render_source_card(index, source, expandable=False)
