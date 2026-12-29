"""Centralized application paths, chunking constants, and model defaults."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT_DIR / ".env"

DATA_DIR = Path(os.getenv("LEXISCOPE_DATA_DIR", str(ROOT_DIR / "data")))
SAMPLES_DIR = DATA_DIR / "samples"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma_db"
CACHE_MASTER_FILE = DATA_DIR / "cache_master.json"

DEFAULT_PDF = SAMPLES_DIR / "laws.pdf"
DEFAULT_DOC_LABEL = "Google v. Oracle (laws.pdf)"

ANALYZER_ID = "standard-1200-100"
ANALYZER_PROFILES = {
    "standard-1200-100": {
        "label": "Standard Legal (1,200 / 100 · BGE-base)",
        "chunk_size": 1200,
        "chunk_overlap": 100,
        "embedding_model": "BAAI/bge-base-en-v1.5",
    },
    "detailed-800-150": {
        "label": "Detailed Clauses (800 / 150 · BGE-base)",
        "chunk_size": 800,
        "chunk_overlap": 150,
        "embedding_model": "BAAI/bge-base-en-v1.5",
    },
    "broad-1500-200": {
        "label": "Broad Context (1,500 / 200 · BGE-base)",
        "chunk_size": 1500,
        "chunk_overlap": 200,
        "embedding_model": "BAAI/bge-base-en-v1.5",
    },
}
_DEFAULT_PROFILE = ANALYZER_PROFILES[ANALYZER_ID]
CHUNK_SIZE = _DEFAULT_PROFILE["chunk_size"]
CHUNK_OVERLAP = _DEFAULT_PROFILE["chunk_overlap"]
TOP_K = 7
FETCH_K = 20

EMBEDDING_MODEL = _DEFAULT_PROFILE["embedding_model"]
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
COLLECTION_NAME = "document_chunks"

DEFAULT_LLM_MODEL = "groq:openai/gpt-oss-120b"
FAST_LLM_MODEL = "groq:openai/gpt-oss-20b"


def resolve_pdf_path(pdf_arg: str) -> str:
    """Resolve a PDF path directly or fall back to data/samples/<filename>."""
    candidate = Path(pdf_arg)
    if candidate.exists():
        return str(candidate)

    sample_candidate = SAMPLES_DIR / candidate.name
    if sample_candidate.exists():
        return str(sample_candidate)

    return pdf_arg
