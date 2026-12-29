"""Offline retrieval benchmark overview page."""

from __future__ import annotations

import textwrap

import streamlit as st

from src.ui.components import metric_card, render_page_header
from src.ui.styles import render_html


def render_evaluation() -> None:
    """Render offline 22-query Google v. Oracle retrieval benchmark metrics and configuration."""
    render_page_header(
        "RETRIEVAL EVALUATION",
        "Measure retrieval quality.",
        "Baseline offline retrieval results from the 22-query Google v. Oracle benchmark. These figures are not automatically recalculated for newly uploaded PDFs.",
    )
    st.write("")

    render_html(
        """
        <div class="ready-pill" style="margin-bottom:13px">
            <span class="ready-dot"></span>
            BASELINE BENCHMARK · GOOGLE v. ORACLE
        </div>
        """
    )

    col_a, col_b, col_c, col_d = st.columns(4, gap="small")
    with col_a:
        metric_card("Hit@3", "86.4%", "Relevant passage in top 3")
    with col_b:
        metric_card("Hit@5", "95.5%", "Relevant passage in top 5")
    with col_c:
        metric_card("MRR", "0.831", "Mean reciprocal rank")
    with col_d:
        metric_card("NDCG@5", "0.861", "Rank-sensitive relevance")

    st.write("")
    left, right = st.columns([1.12, 1], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("**Hybrid retrieval pipeline**")
            st.caption("Stages implemented in the current backend.")
            stages = [
                ("01", "Dense retrieval", "BGE-base embeddings · ChromaDB"),
                ("02", "Lexical retrieval", "BM25Okapi · token-based matching"),
                ("03", "Rank fusion", "Reciprocal Rank Fusion · 0.5 / 0.5 weighting"),
                ("04", "Cross-Encoder reranking", "ms-marco-MiniLM-L-6-v2"),
                ("05", "Context selection", "Top 7 passages passed to the QA chain"),
            ]
            for number, title, detail in stages:
                render_html(
                    f"""
                    <div style="display:flex;gap:13px;padding:12px 0;border-bottom:1px solid #EEEAE2;">
                        <div style="color:#A88B55;font:800 11px Manrope;padding-top:2px;">{number}</div>
                        <div>
                            <div style="color:#334257;font-size:11px;font-weight:800;">{title}</div>
                            <div style="color:#8791A0;font-size:9px;margin-top:3px;">{detail}</div>
                        </div>
                    </div>
                    """
                )

    with right:
        with st.container(border=True):
            st.markdown("**Retrieval hit rate**")
            st.caption("Share of benchmark questions with a relevant passage in the top-k results.")

            render_html(
                """
                <div style="font-size:10px;color:#7E8997;margin:15px 0 5px;">
                    Hit@3 · 86.4%
                </div>
                """
            )
            st.progress(0.864)

            render_html(
                """
                <div style="font-size:10px;color:#7E8997;margin:15px 0 5px;">
                    Hit@5 · 95.5%
                </div>
                """
            )
            st.progress(0.955)

            render_html(
                """
                <div style="font-size:9px;color:#8B95A2;line-height:1.7;margin-top:14px;">
                    These are offline retrieval benchmark metrics,
                    not a guarantee that every generated answer is correct.
                    A new PDF needs its own test queries and relevance labels
                    before document-specific metrics can be calculated.
                </div>
                """
            )

    st.write("")
    with st.container(border=True):
        st.markdown("**Benchmark configuration**")
        st.markdown(
            textwrap.dedent(
                """\
                | Setting | Configuration |
                |---|---|
                | Evaluation document | Google LLC v. Oracle America, Inc. |
                | Query set | 22 benchmark queries |
                | Chunk size / overlap | 1,200 / 100 |
                | Dense embedding model | `BAAI/bge-base-en-v1.5` |
                | Sparse retrieval | `BM25Okapi` |
                | Fusion | RRF, vector weight 0.5 |
                | Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
                | Final context | Top 7 chunks |
                """
            )
        )
