"""Streamlit entrypoint for LexiScope legal document analysis workspace."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from src.ui.pages.documents import render_documents
from src.ui.pages.evaluation import render_evaluation
from src.ui.pages.workspace import render_workspace
from src.ui.sidebar import render_sidebar
from src.ui.state import ensure_runtime, get_active_analyzer_config, init_state
from src.ui.styles import inject_styles


def main() -> None:
    """Configure Streamlit page layout, initialize state, and render active page."""
    os.chdir(ROOT_DIR)
    st.set_page_config(
        page_title="LexiScope | Legal Intelligence",
        page_icon="L",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_styles()
    init_state()
    render_sidebar()

    active_page = st.session_state.page
    runtime = st.session_state.get("runtime")
    active_pdf = st.session_state.get("active_pdf_path")
    active_analyzer_id = get_active_analyzer_config()["analyzer_id"]

    needs_runtime = bool(
        active_pdf
        and (
            runtime is None
            or runtime.get("pdf_path") != active_pdf
            or runtime.get("analyzer_id") != active_analyzer_id
        )
    )

    if needs_runtime and active_page != "Evaluation":
        ensure_runtime()
        if st.session_state.get("runtime") is not None:
            st.rerun()

    with st.container(key=f"page_view_{active_page}"):
        if active_page == "Workspace":
            render_workspace()
        elif active_page == "Documents":
            render_documents()
        else:
            render_evaluation()


if __name__ == "__main__":
    main()
