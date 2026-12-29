"""Multi-document SHA-256 fingerprint registry and per-fingerprint Chroma/chunk caching."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from langchain_core.documents import Document

from src.config.settings import ANALYZER_ID, CACHE_MASTER_FILE, CHROMA_DIR


def compute_file_sha256(file_path: str) -> str:
    """Compute SHA-256 hex digest of a file's raw bytes."""
    file_hash = hashlib.sha256()
    try:
        with open(file_path, "rb") as file:
            while chunk := file.read(8192):
                file_hash.update(chunk)
    except FileNotFoundError:
        return "file_not_found"
    return file_hash.hexdigest()


def compute_fingerprint(
    file_path: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
    analyzer_id: str = ANALYZER_ID,
) -> tuple[str, str]:
    """Return `(fingerprint, pdf_sha256)` keyed by file content + analyzer/chunk/embedding config."""
    pdf_sha256 = compute_file_sha256(file_path)
    if pdf_sha256 == "file_not_found":
        return "file_not_found", "file_not_found"

    config_string = f"{chunk_size}|{chunk_overlap}|{embedding_model}|{analyzer_id}"
    combined = hashlib.sha256()
    combined.update(pdf_sha256.encode("utf-8"))
    combined.update(config_string.encode("utf-8"))
    return combined.hexdigest(), pdf_sha256


def get_fingerprint_dir(fingerprint: str) -> Path:
    """Return the dedicated persistence folder for a document+analyzer fingerprint."""
    return CHROMA_DIR / fingerprint


def get_chunks_file(fingerprint: str) -> Path:
    """Return the cached split-chunks JSON file path for a fingerprint."""
    return get_fingerprint_dir(fingerprint) / "chunks.json"


def _load_registry() -> dict:
    """Load the multi-fingerprint registry from cache_master.json."""
    if not CACHE_MASTER_FILE.exists():
        return {"version": 2, "active_fingerprint": None, "entries": {}}

    try:
        data = json.loads(CACHE_MASTER_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"version": 2, "active_fingerprint": None, "entries": {}}

    if isinstance(data, dict) and isinstance(data.get("entries"), dict):
        return {
            "version": 2,
            "active_fingerprint": data.get("active_fingerprint"),
            "entries": data["entries"],
        }

    return {"version": 2, "active_fingerprint": None, "entries": {}}


def _save_registry(registry: dict) -> None:
    """Persist the multi-fingerprint registry cleanly."""
    CACHE_MASTER_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_MASTER_FILE.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def get_cache_entry(fingerprint: str) -> dict | None:
    """Return saved registry entry if both metadata and persisted Chroma sqlite exist."""
    if fingerprint == "file_not_found":
        return None
    registry = _load_registry()
    entry = registry["entries"].get(fingerprint)
    if not entry:
        return None
    db_dir = get_fingerprint_dir(fingerprint)
    if not (db_dir / "chroma.sqlite3").exists():
        return None
    return entry


def list_cached_entries() -> list[dict]:
    """List all valid persisted document+analyzer cache entries, newest first."""
    registry = _load_registry()
    valid: list[dict] = []
    for fp, entry in registry["entries"].items():
        if (get_fingerprint_dir(fp) / "chroma.sqlite3").exists():
            valid.append(entry)
    valid.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
    return valid


def is_cache_valid(
    pdf_path: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
    analyzer_id: str = ANALYZER_ID,
) -> bool:
    """Check whether a valid persisted Chroma index exists for this PDF and analyzer config."""
    fingerprint, _ = compute_fingerprint(
        pdf_path, chunk_size, chunk_overlap, embedding_model, analyzer_id
    )
    return get_cache_entry(fingerprint) is not None


def save_cached_chunks(fingerprint: str, docs: list) -> None:
    """Persist split Document chunks as JSON so repeat uploads skip PDF re-parsing."""
    chunks_file = get_chunks_file(fingerprint)
    chunks_file.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {"page_content": d.page_content, "metadata": dict(getattr(d, "metadata", {}) or {})}
        for d in docs
    ]
    chunks_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load_cached_chunks(fingerprint: str) -> list[Document] | None:
    """Load pre-split Document chunks from JSON cache if available."""
    chunks_file = get_chunks_file(fingerprint)
    if not chunks_file.exists():
        return None
    try:
        items = json.loads(chunks_file.read_text(encoding="utf-8"))
        return [
            Document(page_content=item["page_content"], metadata=item.get("metadata", {}))
            for item in items
        ]
    except (json.JSONDecodeError, KeyError, TypeError, OSError):
        return None


def save_cache_metadata(
    pdf_path: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
    analyzer_id: str = ANALYZER_ID,
    display_name: str | None = None,
    docs: list | None = None,
    page_count: int | None = None,
    sections: list[str] | None = None,
) -> str:
    """Store fingerprint, analyzer config, and optional split chunks in the registry."""
    fingerprint, pdf_sha256 = compute_fingerprint(
        pdf_path, chunk_size, chunk_overlap, embedding_model, analyzer_id
    )

    if docs is not None:
        save_cached_chunks(fingerprint, docs)

    registry = _load_registry()
    registry["active_fingerprint"] = fingerprint
    registry["entries"][fingerprint] = {
        "fingerprint": fingerprint,
        "pdf_sha256": pdf_sha256,
        "source_pdf": display_name or os.path.basename(pdf_path),
        "analyzer_id": analyzer_id,
        "embedding_model": embedding_model,
        "chunk_config": {"size": chunk_size, "overlap": chunk_overlap},
        "chunk_count": len(docs) if docs is not None else None,
        "page_count": page_count,
        "sections": sections or [],
        "db_dir": str(get_fingerprint_dir(fingerprint)),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    _save_registry(registry)
    print(f" Saved fingerprint '{fingerprint[:12]}...' to: {CACHE_MASTER_FILE}")
    return fingerprint


def _remove_dir_safe(target_dir: Path) -> None:
    """Delete a directory with Windows Chroma file-lock fallback."""
    if not target_dir.exists():
        return
    gc.collect()
    try:
        shutil.rmtree(target_dir)
    except PermissionError:
        client = chromadb.PersistentClient(path=str(target_dir))
        for col in client.list_collections():
            client.delete_collection(col.name)


def clear_db_and_cache_metadata(fingerprint: str | None = None) -> None:
    """Clear a single fingerprint directory (or all cached stores if None), handling Windows locks."""
    if fingerprint:
        registry = _load_registry()
        registry["entries"].pop(fingerprint, None)
        if registry.get("active_fingerprint") == fingerprint:
            registry["active_fingerprint"] = None
        _save_registry(registry)
        _remove_dir_safe(get_fingerprint_dir(fingerprint))
        return

    if CACHE_MASTER_FILE.exists():
        print(f" Deleting cache registry: {CACHE_MASTER_FILE}")
        CACHE_MASTER_FILE.unlink()

    if CHROMA_DIR.exists():
        print(f" Deleting database directory: {CHROMA_DIR}")
        _remove_dir_safe(CHROMA_DIR)
