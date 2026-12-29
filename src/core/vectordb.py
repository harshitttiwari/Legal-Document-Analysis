"""Hybrid dense (Chroma + BGE) and lexical (BM25 + RRF) retrieval with CrossEncoder reranking."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.config.settings import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL, FETCH_K, RERANK_MODEL

DEFAULT_RERANK_MODEL = RERANK_MODEL


@lru_cache(maxsize=4)
def get_embedding_function(embedding_model: str = EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Cache HuggingFaceEmbeddings instance in memory across document switches."""
    return HuggingFaceEmbeddings(model_name=embedding_model)


@lru_cache(maxsize=2)
def get_reranker(rerank_model: str = DEFAULT_RERANK_MODEL) -> CrossEncoder:
    """Cache CrossEncoder reranker instance in memory across document switches."""
    return CrossEncoder(rerank_model)


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric terms for BM25."""
    return re.findall(r"\w+", text.lower())


def hybrid_rerank_search(
    vectordb: Chroma,
    query: str,
    k: int = 5,
    bm25: BM25Okapi = None,
    docs: list = None,
    reranker: CrossEncoder = None,
    fetch_k: int = FETCH_K,
    vector_weight: float = 0.5,
) -> list:
    """Retrieve candidates via Vector + BM25 RRF and optionally rerank with a CrossEncoder."""
    candidate_k = fetch_k if reranker is not None else k
    vec_docs = vectordb.similarity_search(query, k=candidate_k)

    if bm25 is not None and docs:
        bm25_weight = 1.0 - vector_weight
        scores_bm25 = bm25.get_scores(tokenize(query))
        top_bm25_idx = sorted(
            range(len(scores_bm25)),
            key=lambda i: scores_bm25[i],
            reverse=True,
        )[:candidate_k]
        bm25_docs = [docs[i] for i in top_bm25_idx]

        fused: dict[tuple, float] = {}
        doc_map: dict[tuple, object] = {}
        for rank, doc in enumerate(vec_docs, start=1):
            key = (doc.metadata.get("page"), doc.page_content)
            doc_map[key] = doc
            fused[key] = fused.get(key, 0.0) + vector_weight / (60 + rank)

        for rank, doc in enumerate(bm25_docs, start=1):
            key = (doc.metadata.get("page"), doc.page_content)
            doc_map[key] = doc
            fused[key] = fused.get(key, 0.0) + bm25_weight / (60 + rank)

        ranked_keys = sorted(fused.keys(), key=lambda key: fused[key], reverse=True)[:candidate_k]
        candidates = [doc_map[key] for key in ranked_keys]
    else:
        candidates = vec_docs

    if reranker is not None and candidates:
        pairs = [(query, d.page_content) for d in candidates]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in ranked[:k]]

    return candidates[:k]


class HybridRerankRetriever:
    """Retriever combining Chroma vector search, BM25 (RRF), and CrossEncoder reranking."""

    def __init__(
        self,
        vectordb: Chroma,
        docs: list = None,
        k: int = 5,
        fetch_k: int = FETCH_K,
        rerank_model: str = DEFAULT_RERANK_MODEL,
    ):
        self.vectordb = vectordb
        self.docs = docs
        self.k = k
        self.fetch_k = fetch_k
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in docs]) if docs else None
        self.reranker = get_reranker(rerank_model) if rerank_model else None

    def invoke(self, query: str) -> list:
        return hybrid_rerank_search(
            vectordb=self.vectordb,
            query=query,
            k=self.k,
            bm25=self.bm25,
            docs=self.docs,
            reranker=self.reranker,
            fetch_k=self.fetch_k,
        )


def create_vectordb_from_docs(
    docs,
    embedding_model: str = EMBEDDING_MODEL,
    persist_dir: str | Path | None = None,
) -> Chroma:
    """Create and persist a Chroma vector database for the target directory."""
    target_dir = Path(persist_dir) if persist_dir else CHROMA_DIR
    print(f" Creating embeddings with model: {embedding_model} -> {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)
    embedding_function = get_embedding_function(embedding_model)
    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embedding_function,
        persist_directory=str(target_dir),
        collection_name=COLLECTION_NAME,
    )
    print(" Vector database created and saved.")
    return vectordb


def load_existing_vectordb(
    embedding_model: str = EMBEDDING_MODEL,
    persist_dir: str | Path | None = None,
) -> Chroma:
    """Load an existing persisted Chroma vector database from disk."""
    target_dir = Path(persist_dir) if persist_dir else CHROMA_DIR
    print(f" Loading existing vector database from disk: {target_dir}")
    embedding_function = get_embedding_function(embedding_model)
    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(target_dir),
        embedding_function=embedding_function,
    )
