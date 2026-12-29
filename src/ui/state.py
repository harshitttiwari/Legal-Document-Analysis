"""Session state, multi-fingerprint cached runtime initialization, and question routing."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import streamlit as st

from src.config.settings import (
    ANALYZER_ID,
    ANALYZER_PROFILES,
    DEFAULT_DOC_LABEL,
    DEFAULT_PDF,
    ENV_FILE,
    TOP_K,
    UPLOAD_DIR,
)


def init_state() -> None:
    """Populate default Streamlit session state keys on first run."""
    defaults = {
        "page": "Workspace",
        "runtime": None,
        "analyzer_id": ANALYZER_ID,
        "active_pdf_path": str(DEFAULT_PDF) if DEFAULT_PDF.exists() else None,
        "active_doc_name": DEFAULT_DOC_LABEL if DEFAULT_PDF.exists() else None,
        "messages": [],
        "last_follow_up": None,
        "selected_pdf_page": None,
        "pending_upload_path": None,
        "pending_upload_name": None,
        "pending_upload_hash": None,
        "pending_upload_id": None,
        "uploader_nonce": 0,
        "queued_prompt": None,
        "enable_follow_up": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_active_analyzer_config() -> dict[str, Any]:
    """Return active analyzer profile configuration from session state."""
    analyzer_id = st.session_state.get("analyzer_id") or ANALYZER_ID
    if analyzer_id not in ANALYZER_PROFILES:
        analyzer_id = ANALYZER_ID
    return {"analyzer_id": analyzer_id, **ANALYZER_PROFILES[analyzer_id]}


@st.cache_data(max_entries=3, show_spinner=False)
def read_pdf_bytes(pdf_path: str, mtime: float) -> bytes:
    """Read raw PDF bytes cached by path and modification time."""
    return Path(pdf_path).read_bytes()


def save_uploaded_pdf(uploaded_file: Any) -> tuple[str, str]:
    """Persist an uploaded PDF under data/uploads keyed by content hash."""
    payload = uploaded_file.getvalue()
    digest = hashlib.sha256(payload).hexdigest()

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / f"{digest[:24]}.pdf"
    if not destination.exists():
        destination.write_bytes(payload)

    return str(destination), digest


def _representative_document_excerpt(docs: list[Any], max_chars: int = 8500) -> str:
    """Build a representative excerpt sampled evenly across pages and sections."""
    if not docs:
        return ""

    count = min(8, len(docs))
    indices = [0] if count == 1 else sorted({round(i * (len(docs) - 1) / (count - 1)) for i in range(count)})

    parts = []
    for index in indices:
        doc = docs[index]
        metadata = getattr(doc, "metadata", {}) or {}
        page = metadata.get("page", "N/A")
        section = metadata.get("section", "Document")
        text = str(getattr(doc, "page_content", "")).strip()
        if text:
            parts.append(f"[Page {page} | {section}]\n{text[:1400]}")

    return "\n\n---\n\n".join(parts)[:max_chars]


@st.cache_data(max_entries=32, show_spinner=False)
def generate_document_suggestions(
    document_digest: str,
    document_name: str,
    representative_excerpt: str,
) -> list[dict[str, str]]:
    """Generate four starter questions grounded in the active PDF via fast_llm."""
    fallback = [
        {"category": "OVERVIEW", "question": "What is the main purpose and subject of this document?"},
        {"category": "KEY POINTS", "question": "What are the most important findings, terms, or arguments?"},
        {"category": "DEEP ANALYSIS", "question": "Which provisions or arguments deserve closer examination?"},
        {"category": "EVIDENCE", "question": "Which passages best support the document's central points?"},
    ]

    try:
        from pydantic import BaseModel, Field
        from src.config.llm import fast_llm

        class SuggestedQuestion(BaseModel):
            category: str = Field(description="A short category label of two to four words")
            question: str = Field(description="A concise, specific question answerable from this document")

        class SuggestedQuestionSet(BaseModel):
            questions: list[SuggestedQuestion] = Field(
                description="Exactly four distinct questions grounded in this document"
            )

        structured_llm = fast_llm.with_structured_output(SuggestedQuestionSet)
        prompt = f"""
You design starter questions for a professional legal/document
research application.

Generate exactly FOUR useful, distinct questions based only
on the supplied document excerpt.

Document filename: {document_name}

Rules:
- Questions must fit the actual content and document type.
- Do not assume it is a court judgment, contract, policy, invoice or statute unless the excerpt supports that.
- Do not use generic questions that could fit any PDF.
- Cover different useful angles such as overview, key points, deeper analysis and evidence where supported.
- Each question must be concise and answerable from the document.
- Do not invent people, clauses, court holdings, dates or facts.
- Category labels should be short and suitable for UI cards.

DOCUMENT EXCERPT:

{representative_excerpt}
"""

        result = structured_llm.invoke(prompt)
        raw_questions = getattr(result, "questions", None)
        if raw_questions is None and isinstance(result, dict):
            raw_questions = result.get("questions", [])

        cleaned = []
        seen = set()
        for item in raw_questions or []:
            category = item.get("category") if isinstance(item, dict) else getattr(item, "category", None)
            question = item.get("question") if isinstance(item, dict) else getattr(item, "question", None)
            if not question:
                continue

            question = " ".join(str(question).split()).strip()
            category = " ".join(str(category or "EXPLORE").split()).strip().upper()[:24]
            key = question.casefold()

            if question and key not in seen:
                cleaned.append({"category": category or "EXPLORE", "question": question})
                seen.add(key)

            if len(cleaned) == 4:
                break

        for item in fallback:
            if len(cleaned) >= 4:
                break
            if item["question"].casefold() not in seen:
                cleaned.append(item)

        return cleaned[:4]

    except Exception:
        return fallback


@st.cache_resource(max_entries=6, show_spinner=False)
def load_shared_index(
    pdf_path: str,
    fingerprint: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
    analyzer_id: str,
    display_name: str,
) -> dict[str, Any]:
    """Load or build persistent per-fingerprint chunks, Chroma vector store, and retriever."""
    from dotenv import load_dotenv

    load_dotenv(ENV_FILE)
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY was not found. Add it to the project's .env file.")

    from src.core.cache_handler import (
        clear_db_and_cache_metadata,
        get_cache_entry,
        get_fingerprint_dir,
        load_cached_chunks,
        save_cache_metadata,
    )
    from src.core.pdf_loader import load_and_split_pdf
    from src.core.vectordb import HybridRerankRetriever, create_vectordb_from_docs, load_existing_vectordb

    db_dir = get_fingerprint_dir(fingerprint)
    cached_entry = get_cache_entry(fingerprint)
    docs = load_cached_chunks(fingerprint) if cached_entry is not None else None
    if not docs:
        docs = load_and_split_pdf(pdf_path, chunk_size, chunk_overlap)
    if not docs:
        raise RuntimeError(
            "The PDF could not be read or produced no text chunks. Check that it is a text-readable PDF."
        )

    if cached_entry is not None:
        vectordb = load_existing_vectordb(embedding_model, persist_dir=db_dir)
        cache_status = f"Loaded existing fingerprint cache ({fingerprint[:8]})"
    else:
        clear_db_and_cache_metadata(fingerprint)
        vectordb = create_vectordb_from_docs(docs, embedding_model, persist_dir=db_dir)
        cache_status = f"Saved new fingerprint cache ({fingerprint[:8]})"

    page_numbers = [
        int(doc.metadata["page"])
        for doc in docs
        if str((getattr(doc, "metadata", {}) or {}).get("page", "")).isdigit()
    ]
    sections = sorted({
        str((getattr(doc, "metadata", {}) or {}).get("section", "Document"))
        for doc in docs
    })
    page_count = max(page_numbers) if page_numbers else None

    if cached_entry is None:
        save_cache_metadata(
            pdf_path=pdf_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embedding_model=embedding_model,
            analyzer_id=analyzer_id,
            display_name=display_name,
            docs=docs,
            page_count=page_count,
            sections=sections,
        )

    retriever = HybridRerankRetriever(vectordb, docs=docs, k=TOP_K)

    return {
        "docs": docs,
        "vectordb": vectordb,
        "retriever": retriever,
        "chunk_count": len(docs),
        "page_count": page_count,
        "sections": sections,
        "cache_status": cache_status,
        "fingerprint": fingerprint,
    }


def build_runtime(pdf_path: str, display_name: str, analyzer_cfg: dict[str, Any]) -> dict[str, Any]:
    """Build session-isolated QA runtime reusing the per-fingerprint vector store and retriever."""
    from langchain_core.tools import Tool

    from src.core.agent_tools import run_agent
    from src.core.auto_questioner import generate_follow_up, resolve_follow_up
    from src.core.cache_handler import compute_fingerprint
    from src.core.qa_chain import get_qa_chain

    chunk_size = analyzer_cfg["chunk_size"]
    chunk_overlap = analyzer_cfg["chunk_overlap"]
    embedding_model = analyzer_cfg["embedding_model"]
    analyzer_id = analyzer_cfg["analyzer_id"]

    fingerprint, pdf_sha256 = compute_fingerprint(
        pdf_path, chunk_size, chunk_overlap, embedding_model, analyzer_id
    )

    shared = load_shared_index(
        pdf_path=pdf_path,
        fingerprint=fingerprint,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_model=embedding_model,
        analyzer_id=analyzer_id,
        display_name=display_name,
    )

    qa_chain = get_qa_chain(
        shared["vectordb"],
        docs=shared["docs"],
        k=TOP_K,
        retriever=shared["retriever"],
    )

    source_holder: dict[str, list[Any]] = {"docs": []}

    def run_document_qa(query: str) -> str:
        result = qa_chain.invoke({"question": query})
        source_holder["docs"] = result.get("source_documents", []) or []
        return result.get("answer", result.get("result", "No answer was generated."))

    document_tool = Tool(
        name="Document_QA_System",
        func=run_document_qa,
        description=(
            f"Primary and authoritative tool for questions about the active document '{display_name}'. "
            "Use it for questions about the document's facts, arguments, parties, terms, sections, "
            "obligations, holdings, dates, figures or conclusions."
        ),
    )

    excerpt = _representative_document_excerpt(shared["docs"])
    suggestions = generate_document_suggestions(fingerprint, display_name, excerpt)

    return {
        "pdf_path": pdf_path,
        "display_name": display_name,
        "file_digest": pdf_sha256,
        "fingerprint": fingerprint,
        "analyzer_id": analyzer_id,
        "source_holder": source_holder,
        "document_tool": document_tool,
        "run_agent": run_agent,
        "generate_follow_up": generate_follow_up,
        "resolve_follow_up": resolve_follow_up,
        "chunk_count": shared["chunk_count"],
        "page_count": shared["page_count"],
        "sections": shared["sections"],
        "cache_status": shared["cache_status"],
        "suggestions": suggestions,
    }


def ensure_runtime() -> None:
    """Ensure runtime is initialized for the active PDF and analyzer profile."""
    pdf_path = st.session_state.get("active_pdf_path")
    if not pdf_path or not Path(pdf_path).exists():
        st.session_state.runtime = None
        return

    analyzer_cfg = get_active_analyzer_config()
    existing = st.session_state.get("runtime")
    if (
        existing
        and existing.get("pdf_path") == pdf_path
        and existing.get("analyzer_id") == analyzer_cfg["analyzer_id"]
    ):
        return

    try:
        doc_label = st.session_state.get("active_doc_name") or Path(pdf_path).name
        with st.status(f"Preparing {doc_label}…", expanded=False) as status:
            status.write(f"Analyzer: `{analyzer_cfg['label']}`")
            runtime = build_runtime(pdf_path, doc_label, analyzer_cfg)
            status.update(label=runtime["cache_status"], state="complete", expanded=False)

        st.session_state.runtime = runtime
    except Exception as exc:
        st.session_state.runtime = None
        st.error(f"Document preparation failed: {exc}")


def switch_document(pdf_path: str, display_name: str) -> None:
    """Reset workspace state to switch to a different PDF document or analyzer."""
    st.session_state.active_pdf_path = pdf_path
    st.session_state.active_doc_name = display_name
    st.session_state.runtime = None
    st.session_state.messages = []
    st.session_state.last_follow_up = None
    st.session_state.selected_pdf_page = None
    st.session_state.pending_upload_path = None
    st.session_state.pending_upload_name = None
    st.session_state.pending_upload_hash = None
    st.session_state.pending_upload_id = None
    st.session_state.uploader_nonce = st.session_state.get("uploader_nonce", 0) + 1
    st.session_state.queued_prompt = None


def _source_to_dict(doc: Any) -> dict[str, Any]:
    metadata = getattr(doc, "metadata", {}) or {}
    return {
        "page": metadata.get("page", "N/A"),
        "section": metadata.get("section", "Document"),
        "content": getattr(doc, "page_content", ""),
    }


def process_question(question: str) -> None:
    """Route a user question through Document QA or web search and append results to session state."""
    runtime = st.session_state.get("runtime")
    if not runtime:
        st.error("Upload or select a PDF before asking a question.")
        return

    st.session_state.messages.append({"role": "user", "content": question})
    query_to_process = question
    runtime["source_holder"]["docs"] = []

    try:
        with st.spinner("Finding your answer…"):
            previous_follow_up = st.session_state.get("last_follow_up")
            if previous_follow_up and st.session_state.get("enable_follow_up", False):
                try:
                    intent, resolved = runtime["resolve_follow_up"](question, previous_follow_up)
                    if intent == "answer_to_follow_up" and resolved.strip():
                        query_to_process = resolved.strip()
                except Exception:
                    query_to_process = question

            response = runtime["run_agent"](query_to_process, runtime["document_tool"])
            answer = str(response.get("output", "No answer was generated.")).strip()
            steps = response.get("intermediate_steps", []) or []

            explicit_route = response.get("route")
            last_tool = steps[-1][0] if steps else None
            tool_name = (
                getattr(last_tool, "name", getattr(last_tool, "tool", ""))
                if last_tool
                else ""
            )

            if explicit_route == "Web search" or (not explicit_route and tool_name == "web_search"):
                route = "Web search"
                web_context = str(steps[-1][1]) if steps else ""
                sources = []
            elif explicit_route == "Document + Web":
                route = "Document + Web"
                web_context = str(steps[-1][1]) if steps else ""
                sources = [_source_to_dict(doc) for doc in runtime["source_holder"].get("docs", [])]
            else:
                route = "Document QA"
                web_context = ""
                sources = [_source_to_dict(doc) for doc in runtime["source_holder"].get("docs", [])]

            st.session_state.last_follow_up = None
            if route == "Document QA" and st.session_state.get("enable_follow_up", False):
                try:
                    follow_up = runtime["generate_follow_up"](answer, query_to_process)
                    st.session_state.last_follow_up = follow_up.strip() if follow_up else None
                except Exception:
                    st.session_state.last_follow_up = None

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "route": route,
                "sources": sources,
                "web_context": web_context,
                "follow_up": st.session_state.last_follow_up,
                "resolved_query": query_to_process if query_to_process != question else None,
            })

    except Exception as exc:
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"The request could not be completed: {exc}",
            "route": "Error",
            "sources": [],
            "web_context": "",
            "follow_up": None,
        })
        st.session_state.last_follow_up = None


def latest_evidence_message() -> dict[str, Any] | None:
    """Return the most recent assistant message for the evidence panel."""
    for message in reversed(st.session_state.get("messages", [])):
        if message.get("role") == "assistant":
            return message
    return None
