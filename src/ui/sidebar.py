"""Sidebar navigation, active document status, PDF upload, and preferences."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from src.config.settings import DEFAULT_DOC_LABEL, DEFAULT_PDF
from src.core.cache_handler import is_cache_valid
from src.ui.components import render_brand
from src.ui.state import get_active_analyzer_config, save_uploaded_pdf, switch_document
from src.ui.styles import render_html


def render_sidebar() -> None:
    """Render sidebar navigation, document controls, and assistant preferences."""
    with st.sidebar:
        render_brand()

        st.markdown('<div class="sidebar-section">Navigate</div>', unsafe_allow_html=True)

        pages = ["Workspace", "Documents", "Evaluation"]
        if st.session_state.page not in pages:
            st.session_state.page = "Workspace"

        st.radio("Navigation", pages, key="page", label_visibility="collapsed")

        st.markdown('<div class="sidebar-section">Active document</div>', unsafe_allow_html=True)

        runtime = st.session_state.get("runtime")
        active_path = st.session_state.get("active_pdf_path")
        analyzer_cfg = get_active_analyzer_config()

        if (
            runtime
            and runtime.get("pdf_path") == active_path
            and runtime.get("analyzer_id") == analyzer_cfg["analyzer_id"]
        ):
            page_text = f"{runtime['page_count']} pages" if runtime.get("page_count") else "PDF loaded"
            render_html(
                f"""
                <div class="sidebar-document">
                    <div class="sidebar-document-name">{html.escape(runtime['display_name'])}</div>
                    <div class="sidebar-document-meta">{page_text} · Ready for questions</div>
                </div>
                """
            )
        elif st.session_state.get("active_doc_name"):
            render_html(
                f"""
                <div class="sidebar-document">
                    <div class="sidebar-document-name">{html.escape(st.session_state.active_doc_name)}</div>
                    <div class="sidebar-document-meta">Selected · Preparing workspace</div>
                </div>
                """
            )
        else:
            st.caption("No active document")

        uploaded = st.file_uploader(
            "Upload a legal PDF",
            type=["pdf"],
            key=f"pdf_uploader_{st.session_state.get('uploader_nonce', 0)}",
            help="Upload any PDF to ask questions about it. Opening a new PDF switches the workspace to that document.",
        )

        if uploaded is not None:
            upload_key = getattr(uploaded, "file_id", None)
            if not upload_key or upload_key != st.session_state.pending_upload_id:
                path, digest = save_uploaded_pdf(uploaded)
                if (
                    digest != st.session_state.pending_upload_hash
                    or uploaded.name != st.session_state.pending_upload_name
                ):
                    st.session_state.pending_upload_path = path
                    st.session_state.pending_upload_name = uploaded.name
                    st.session_state.pending_upload_hash = digest
                st.session_state.pending_upload_id = upload_key or f"{uploaded.name}:{digest}"

            pending_path = st.session_state.pending_upload_path
            cached_hit = bool(
                pending_path
                and is_cache_valid(
                    pending_path,
                    analyzer_cfg["chunk_size"],
                    analyzer_cfg["chunk_overlap"],
                    analyzer_cfg["embedding_model"],
                    analyzer_cfg["analyzer_id"],
                )
            )
            cache_note = "Saved fingerprint found — opens from cache" if cached_hit else "New document — will build & cache"

            render_html(
                f"""
                <div class="sidebar-pending">
                    Ready to open: <strong>{html.escape(uploaded.name)}</strong><br>
                    <span class="sidebar-pending-badge">{html.escape(cache_note)}</span>
                </div>
                """
            )

            if st.button("Open uploaded PDF", type="primary", use_container_width=True):
                switch_document(st.session_state.pending_upload_path, st.session_state.pending_upload_name)
                st.rerun()

        is_sample_active = bool(
            DEFAULT_PDF.exists()
            and runtime is not None
            and active_path
            and Path(active_path).resolve() == DEFAULT_PDF.resolve()
        )

        if DEFAULT_PDF.exists() and not is_sample_active:
            if st.button("Switch back to sample case (Google v. Oracle)", use_container_width=True):
                switch_document(str(DEFAULT_PDF), DEFAULT_DOC_LABEL)
                st.rerun()

        st.toggle(
            "Suggest follow-up questions",
            key="enable_follow_up",
            help="Suggests one helpful next question after each document answer. Keep off for faster replies.",
        )
