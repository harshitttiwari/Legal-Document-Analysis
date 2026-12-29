"""Document library, analyzer configuration, and persistent fingerprint cache view."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from src.config.settings import ANALYZER_PROFILES, DEFAULT_PDF, SAMPLES_DIR, UPLOAD_DIR
from src.core.cache_handler import list_cached_entries
from src.ui.components import metric_card, render_document_strip, render_page_header
from src.ui.state import read_pdf_bytes, switch_document
from src.ui.styles import render_html


def _resolve_entry_pdf_path(entry: dict, active_runtime: dict | None) -> str | None:
    """Resolve an existing local PDF path for a saved fingerprint entry."""
    if active_runtime and active_runtime.get("fingerprint") == entry.get("fingerprint"):
        return active_runtime.get("pdf_path")

    pdf_sha = entry.get("pdf_sha256", "")
    upload_candidate = UPLOAD_DIR / f"{pdf_sha[:24]}.pdf"
    if pdf_sha and upload_candidate.exists():
        return str(upload_candidate)

    sample_candidate = SAMPLES_DIR / str(entry.get("source_pdf", ""))
    if sample_candidate.exists():
        return str(sample_candidate)

    if str(entry.get("source_pdf", "")).startswith("Google v. Oracle") and DEFAULT_PDF.exists():
        return str(DEFAULT_PDF)

    return None


def _on_analyzer_change() -> None:
    """Sync selected analyzer profile and force workspace rebuild/load for the new fingerprint."""
    selected = st.session_state.get("analyzer_profile_selector")
    if selected and selected != st.session_state.get("analyzer_id"):
        st.session_state.analyzer_id = selected
        st.session_state.runtime = None


def render_documents() -> None:
    """Render document overview metrics, analyzer selector, sections, and cached fingerprints."""
    render_page_header(
        "DOCUMENT LIBRARY",
        "Manage your legal material.",
        "Review your active PDF, switch analyzers, and inspect saved document fingerprints.",
    )
    st.write("")

    runtime = st.session_state.get("runtime")
    if not runtime:
        st.info("No document is loaded yet. Upload a PDF from the left menu or switch to the sample case.")
        return

    render_document_strip(runtime)
    st.write("")

    pages = str(runtime.get("page_count") or "—")
    sections_count = str(len(runtime.get("sections", [])))

    col_a, col_b, col_c, col_d = st.columns(4, gap="small")
    with col_a:
        metric_card("Searchable blocks", f"{runtime['chunk_count']:,}", "Document pieces used for lookup")
    with col_b:
        metric_card("Document pages", pages, "Total pages in PDF")
    with col_c:
        metric_card("Detected sections", sections_count, "Headings found in document")
    with col_d:
        metric_card("Fingerprint cache", runtime["fingerprint"][:10], runtime.get("cache_status", ""))

    st.write("")

    with st.container(border=True):
        st.markdown("**Analyzer settings**")
        st.caption(
            "Changing the analyzer creates a new fingerprint and stores a separate embedding cache, "
            "while keeping your previous fingerprints intact."
        )

        profile_ids = list(ANALYZER_PROFILES.keys())
        current_id = st.session_state.get("analyzer_id") or profile_ids[0]
        if current_id not in profile_ids:
            current_id = profile_ids[0]

        st.session_state["analyzer_profile_selector"] = current_id

        st.selectbox(
            "Document analyzer",
            options=profile_ids,
            format_func=lambda key: ANALYZER_PROFILES[key]["label"],
            key="analyzer_profile_selector",
            on_change=_on_analyzer_change,
        )

    st.write("")
    st.markdown('<div class="section-title">Sections in this document</div>', unsafe_allow_html=True)
    render_html(
        """
        <div class="section-caption">
            Major parts automatically identified in the uploaded PDF.
        </div>
        """
    )

    section_columns = st.columns(2, gap="small")
    for index, section in enumerate(runtime.get("sections", [])):
        with section_columns[index % 2]:
            render_html(
                f"""
                <div class="surface-card" style="padding:12px 14px;margin:5px 0">
                    <div style="font-size:11px;font-weight:750;color:#35445A;">
                        {html.escape(section)}
                    </div>
                </div>
                """
            )

    st.write("")
    cached_entries = list_cached_entries()
    if cached_entries:
        st.markdown('<div class="section-title">Saved document caches</div>', unsafe_allow_html=True)
        render_html(
            """
            <div class="section-caption">
                Previously indexed PDF + analyzer combinations saved on disk. Re-uploading the same PDF reuses its saved cache automatically.
            </div>
            """
        )

        for entry in cached_entries:
            fp = entry.get("fingerprint", "")
            is_current = fp == runtime.get("fingerprint")
            cfg = entry.get("chunk_config", {})
            detail = (
                f"Fingerprint {fp[:12]} · {entry.get('analyzer_id', 'default')} "
                f"({cfg.get('size', '?')}/{cfg.get('overlap', '?')}) · "
                f"{entry.get('page_count') or '?'} pages · {entry.get('chunk_count') or '?'} blocks"
            )
            with st.container(border=True):
                col_info, col_action = st.columns([0.78, 0.22], gap="small")
                with col_info:
                    st.markdown(f"**{entry.get('source_pdf', 'Unknown PDF')}**")
                    st.caption(detail)
                with col_action:
                    if is_current:
                        render_html('<div style="text-align:right;padding-top:6px"><span class="ready-pill"><span class="ready-dot"></span> ACTIVE</span></div>')
                    else:
                        entry_pdf = _resolve_entry_pdf_path(entry, runtime)
                        if entry_pdf and st.button("Load cached", key=f"load_cached_{fp[:12]}", use_container_width=True):
                            target_analyzer = entry.get("analyzer_id")
                            if target_analyzer in ANALYZER_PROFILES:
                                st.session_state.analyzer_id = target_analyzer
                            switch_document(entry_pdf, str(entry.get("source_pdf", Path(entry_pdf).name)))
                            st.rerun()

    st.write("")
    with st.container(border=True):
        st.markdown("**Original PDF**")
        pdf_path = Path(runtime["pdf_path"])
        if not pdf_path.exists():
            fallback_path = _resolve_entry_pdf_path(
                {
                    "fingerprint": runtime.get("fingerprint"),
                    "pdf_sha256": runtime.get("file_digest"),
                    "source_pdf": runtime.get("display_name"),
                },
                None,
            )
            if fallback_path:
                pdf_path = Path(fallback_path)

        if pdf_path.exists():
            file_bytes = read_pdf_bytes(str(pdf_path), pdf_path.stat().st_mtime)
            st.download_button(
                "Download original document",
                data=file_bytes,
                file_name=runtime["display_name"],
                mime="application/pdf",
                key="download_original_document",
            )
        else:
            st.caption("Original PDF file is no longer present on disk.")
        st.caption(
            "Each document and analyzer combination keeps its own persistent fingerprint cache."
        )
