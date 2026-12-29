# 🤖 RAG & Agent-Powered Document Analysis System

[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B.svg?logo=streamlit&logoColor=white)](https://lexiscope.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-v1%2B-green.svg)](https://www.langchain.com/)
[![Groq](https://img.shields.io/badge/LLM-Groq%20GPT--OSS--120B%20%2F%2020B-orange.svg)](https://console.groq.com/)
[![ChromaDB](https://img.shields.io/badge/VectorDB-Chroma-purple.svg)](https://www.trychroma.com/)

🚀 **Live App:** https://lexiscope.streamlit.app/

A modular **Retrieval-Augmented Generation (RAG)** and **Tool-Routing Agent** system for deep legal and technical document analysis. Built with **LangChain**, **Groq (`openai/gpt-oss-120b` & `openai/gpt-oss-20b`)**, **PyMuPDF4LLM**, **ChromaDB**, **BM25**, and **Cross-Encoder** reranking, it provides grounded `[Page X | Section]` citations, multi-fingerprint caching, structured follow-up resolution, and offline retrieval benchmarking.

---

## 🌟 Key Features

- 📄 **Markdown-Aware PDF Ingestion & Section Tagging (`src/core/pdf_loader.py`)**:
  - Uses `PyMuPDF4LLMLoader` to extract complex multi-column PDFs and tables into Markdown.
  - Normalizes page numbers to **1-indexed** metadata and performs page-level legal section tagging (`Syllabus`, `Majority Opinion`, `Appendix`, `Dissent`) to avoid conflating majority holdings with dissents.
  - Splits pages with `RecursiveCharacterTextSplitter` using Markdown separators (`["\n# ", "\n## ", "\n### ", "\n\n", "\n", " ", ""]`) at `CHUNK_SIZE = 1200` and `CHUNK_OVERLAP = 100` (with configurable profiles in `ANALYZER_PROFILES`).
- 🔍 **Hybrid + Cross-Encoder Rerank Retrieval (`src/core/vectordb.py`)**:
  - Combines **Dense Vector Search** (`BAAI/bge-base-en-v1.5` on ChromaDB, `fetch_k=20`) with **Lexical Search** (`BM25Okapi`) via **Reciprocal Rank Fusion (RRF)** (`0.5 / 0.5` weight).
  - Reranks fused candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` down to the top `k=7` chunks, keeping embedding and reranker instances cached via `@lru_cache`.
- ⚡ **Multi-Document SHA-256 Fingerprint Cache (`src/core/cache_handler.py`)**:
  - Tracks `(pdf_sha256, chunk_size, chunk_overlap, embedding_model, analyzer_id)` fingerprints inside `data/cache_master.json`.
  - Stores per-fingerprint Chroma collections and pre-split `chunks.json` under `data/chroma_db/<fingerprint>/`, avoiding redundant parsing and embedding on unchanged documents.
- 🔀 **Document-First Structured Tool Router (`src/core/agent_tools.py`)**:
  - Uses `fast_llm.with_structured_output(RouteDecision)` (`openai/gpt-oss-20b`) to route each query to:
    - **`document`** (`Document_QA_System`, default): Grounded document Q&A.
    - **`web`** (`web_search`): Live DuckDuckGo (`DDGS`) web lookup with local date/time context.
    - **`hybrid`**: Document Q&A combined with live web synthesis for post-document updates or rule comparisons.
- 💬 **Grounded Conversational QA & Follow-Up Loop (`src/core/qa_chain.py`, `src/core/auto_questioner.py`)**:
  - Enforces strict grounding to retrieved `[Page X | Section]` excerpts and manages conversation history using `trim_messages(..., max_tokens=1500, token_counter=count_tokens_approximately)`.
  - Automatically generates concise next-step questions (`FollowUpQuestion`) and rewrites short user replies (`IntentResult`) into standalone queries.
- 🧪 **Offline Chunking Grid Search & RAGAS Notebooks (`src/cli/tune_chunk.py`, `notebooks/`)**:
  - Evaluates chunk sizes (`500`–`1500`) and overlaps (`100`–`300`) with zero LLM API calls, measuring `Hit@3`, `Hit@5`, `MRR`, `Precision@5`, and `NDCG@5`.

---

## 🏗️ System Architecture & Flow

```mermaid
flowchart TD
    subgraph INGEST["1. Document Ingestion and Multi-Fingerprint Cache"]
        PDF["PDF Document (data/samples or CLI path)"]
        FP["compute_fingerprint (SHA-256 of PDF and Config)"]
        CACHE_CHK{"Valid Cache Entry in cache_master.json"}
        LOAD_IDX["Load Persisted ChromaDB Index and chunks.json"]
        EXTRACT["PyMuPDF4LLMLoader (Markdown + Section Tagging)"]
        SPLIT["RecursiveCharacterTextSplitter (1200 / 100)"]
        SAVE_IDX["Embed with BAAI/bge-base-en-v1.5 and Persist Index"]

        PDF --> FP --> CACHE_CHK
        CACHE_CHK -->|Hit| LOAD_IDX
        CACHE_CHK -->|Miss or Rebuild| EXTRACT --> SPLIT --> SAVE_IDX
    end

    subgraph AGENT["2. Query Routing, Hybrid Retrieval and Grounded QA"]
        USER["User Query in CLI or UI"]
        FUP_CHK{"Prior Follow-Up Suggested"}
        RESOLVE["resolve_follow_up (gpt-oss-120b Intent Rewrite)"]
        ROUTER["_classify_route (gpt-oss-20b RouteDecision)"]

        ROUTE_DOC["Route: document"]
        ROUTE_HYB["Route: hybrid"]
        ROUTE_WEB["Route: web"]

        DENSE["Chroma Vector Search (BGE-base Top 20)"]
        BM25["BM25Okapi Lexical Search (Top 20)"]
        RRF["Reciprocal Rank Fusion (0.5 / 0.5 Weights)"]
        RERANK["CrossEncoder Rerank (MiniLM-L-6-v2 Top 7)"]
        QA["Grounded QA Chain (gpt-oss-120b + Trimmed History)"]

        WEB_SEARCH["DuckDuckGo web_search (DDGS Top 5)"]
        WEB_SYNTH["Web Synthesis (gpt-oss-120b)"]
        HYB_SYNTH["Document + Web Synthesis (gpt-oss-120b)"]
        NEXT_Q["generate_follow_up (Suggested Next Question)"]
        OUT["Final Answer with Page and Section Citations"]

        USER --> FUP_CHK
        FUP_CHK -->|Yes| RESOLVE --> ROUTER
        FUP_CHK -->|No| ROUTER

        ROUTER -->|document| ROUTE_DOC
        ROUTER -->|hybrid| ROUTE_HYB
        ROUTER -->|web| ROUTE_WEB

        ROUTE_DOC --> DENSE
        ROUTE_DOC --> BM25
        DENSE --> RRF
        BM25 --> RRF
        RRF --> RERANK --> QA

        QA -->|document route| NEXT_Q --> OUT

        ROUTE_HYB --> DENSE
        ROUTE_HYB --> BM25
        ROUTE_HYB --> WEB_SEARCH
        QA -->|hybrid route| HYB_SYNTH
        WEB_SEARCH -->|hybrid route| HYB_SYNTH --> OUT

        ROUTE_WEB --> WEB_SEARCH
        WEB_SEARCH -->|web route| WEB_SYNTH --> OUT
    end

    INGEST -.->|ChromaDB + BM25 Chunks| AGENT
```

---

## 📈 Retrieval Benchmark (`data/samples/laws.pdf`, 22-Query Grid Search)

| Stage | Config (`size / overlap`) | `Hit@3` | `Hit@5` | `MRR` | `NDCG@5` |
|---|---|---:|---:|---:|---:|
| Baseline (`all-MiniLM-L6-v2`, Vector-only) | `1000 / 200` | 59.1% | 68.2% | 0.508 | — |
| Step 1 (`BAAI/bge-base-en-v1.5`, Vector-only) | `1000 / 200` | 63.6% | 72.7% | 0.536 | — |
| Step 2 (`BAAI/bge-base-en-v1.5` + BM25 Hybrid) | `1000 / 200` | 72.7% | 86.4% | 0.625 | — |
| Step 3 (+ CrossEncoder Rerank, Tuned) | `1200 / 100` | 86.4% | 95.5% | 0.821 | 0.847 |
| **Step 4 (+ Markdown-Aware Separators)** | **`1200 / 100`** | **86.4%** | **95.5%** | **0.831** | **0.861** |

> Also evaluated on **`data/samples/warhol_v_goldsmith.pdf`** (*Andy Warhol Foundation v. Goldsmith*, 22-query set): **100.0% `Hit@3`**, **100.0% `Hit@5`**, **0.879 `MRR`**, **0.901–0.910 `NDCG@5`**.

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Primary Reasoning LLM | Groq (`openai/gpt-oss-120b`) |
| Structured Query Router | Groq (`openai/gpt-oss-20b`) via `RouteDecision` |
| Orchestration | LangChain (`langchain`, `langchain-core`, `langchain-text-splitters`) |
| Embeddings | `BAAI/bge-base-en-v1.5` (`langchain-huggingface`) |
| Vector Store | ChromaDB (`langchain-chroma`, per-fingerprint persistent storage) |
| Lexical & Reranking | `rank-bm25` (`BM25Okapi`) + `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| PDF Extraction | `PyMuPDF4LLMLoader` (`langchain-pymupdf4llm`) |
| Web Search | DuckDuckGo (`ddgs`) |

---

## 📁 Project Structure

```text
RAG-and-Agent-Powered-Document-analysis/
├── src/
│   ├── config/
│   │   ├── settings.py          # Centralized paths (data/), analyzer profiles & model defaults
│   │   └── llm.py               # Groq LLM initialization (gpt-oss-120b & gpt-oss-20b)
│   ├── core/
│   │   ├── pdf_loader.py        # PyMuPDF4LLMLoader, section tagging & Markdown-aware splitter
│   │   ├── cache_handler.py     # Multi-document SHA-256 registry, Chroma & chunks.json caching
│   │   ├── vectordb.py          # ChromaDB + BM25 RRF + CrossEncoder HybridRerankRetriever
│   │   ├── qa_chain.py          # Grounded RAG chain & token-trimmed conversation memory
│   │   ├── agent_tools.py       # 3-way RouteDecision classifier (document / web / hybrid)
│   │   └── auto_questioner.py   # Structured-output follow-up intent resolver & generator
│   └── cli/
│       ├── main.py              # Interactive CLI application
│       └── tune_chunk.py        # Local chunking & hybrid retrieval grid-search tuner
├── data/
│   ├── samples/                 # Sample PDFs (laws.pdf, warhol_v_goldsmith.pdf)
│   ├── chroma_db/               # Per-fingerprint persistent Chroma DB & chunks (gitignored)
│   └── cache_master.json        # SHA-256 fingerprint registry (gitignored)
├── notebooks/
│   ├── content.ipynb            # Exploration & inspection notebook
│   └── eval_ragas.ipynb         # End-to-end RAGAS evaluation notebook
├── cli.py                       # Thin root launcher for the CLI app
├── .env.example                 # Environment variable template
├── requirements.txt             # Python dependencies
└── README.md
```

---

## ⚙️ Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and set your [Groq API Key](https://console.groq.com/keys):
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Run the Interactive CLI
```bash
# Defaults to data/samples/laws.pdf
python cli.py

# Target another sample PDF or custom file path, optionally forcing cache rebuild
python cli.py --pdf warhol_v_goldsmith.pdf --rebuild
```

### 4. Run the Retrieval Grid-Search Tuner
```bash
# Quick comparison (1200/100 vs 1000/300) on laws.pdf with zero LLM API calls
python -m src.cli.tune_chunk --quick

# Full grid search on another dataset or ablation mode
python -m src.cli.tune_chunk --pdf warhol_v_goldsmith.pdf
python -m src.cli.tune_chunk --no-hybrid --no-rerank
```
