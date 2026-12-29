"""Command-line interactive Q&A interface with per-fingerprint hybrid retrieval and tool routing."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv
from langchain_core.tools import Tool

from src.config.settings import (
    ANALYZER_ID,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    ENV_FILE,
    resolve_pdf_path,
)
from src.core.agent_tools import run_agent
from src.core.auto_questioner import generate_follow_up, resolve_follow_up
from src.core.cache_handler import (
    clear_db_and_cache_metadata,
    compute_fingerprint,
    get_fingerprint_dir,
    is_cache_valid,
    load_cached_chunks,
    save_cache_metadata,
)
from src.core.pdf_loader import load_and_split_pdf
from src.core.qa_chain import get_qa_chain
from src.core.vectordb import create_vectordb_from_docs, load_existing_vectordb

load_dotenv(ENV_FILE)
API_KEY = os.getenv("GROQ_API_KEY")


def main() -> None:
    parser = argparse.ArgumentParser(description="Legal Document Q&A CLI with Hybrid Retrieval & Tool Router")
    parser.add_argument("--pdf", type=str, default="laws.pdf", help="PDF path or filename inside data/samples/.")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild for this document's fingerprint.")
    args = parser.parse_args()

    if not API_KEY:
        print(" Error: GROQ_API_KEY not found in .env file.")
        return

    pdf_path = resolve_pdf_path(args.pdf)
    fingerprint, _ = compute_fingerprint(pdf_path, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL, ANALYZER_ID)
    db_dir = get_fingerprint_dir(fingerprint)

    if args.rebuild:
        clear_db_and_cache_metadata(fingerprint)

    if not args.rebuild and is_cache_valid(pdf_path, CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL, ANALYZER_ID):
        docs = load_cached_chunks(fingerprint) or load_and_split_pdf(pdf_path, CHUNK_SIZE, CHUNK_OVERLAP)
        if docs is None:
            return
        vectordb = load_existing_vectordb(EMBEDDING_MODEL, persist_dir=db_dir)
    else:
        docs = load_and_split_pdf(pdf_path, CHUNK_SIZE, CHUNK_OVERLAP)
        if docs is None:
            return
        print(" Cache miss or rebuild forced: Building per-fingerprint vector database...")
        clear_db_and_cache_metadata(fingerprint)
        vectordb = create_vectordb_from_docs(docs, EMBEDDING_MODEL, persist_dir=db_dir)
        save_cache_metadata(
            pdf_path,
            CHUNK_SIZE,
            CHUNK_OVERLAP,
            EMBEDDING_MODEL,
            ANALYZER_ID,
            docs=docs,
        )

    qa_chain = get_qa_chain(vectordb, docs=docs)

    def run_qa_and_print_sources(query: str) -> str:
        response = qa_chain.invoke({"question": query})
        answer = response.get("answer", response.get("result", "No answer found."))
        source_docs = response.get("source_documents", [])
        if source_docs:
            print("\n--- Sources from Document ---")
            for i, doc in enumerate(source_docs):
                source_preview = doc.page_content[:200].replace("\n", " ") + "..."
                page = doc.metadata.get("page", "N/A")
                section = doc.metadata.get("section", "")
                sec_label = f" ({section})" if section else ""
                print(f"[{i + 1}] Page {page}{sec_label}: {source_preview}")
            print("---------------------------")
        return answer

    document_tool = Tool(
        name="Document_QA_System",
        func=run_qa_and_print_sources,
        description=(
            f"This is your primary and most authoritative tool for answering questions about "
            f"the document named '{os.path.basename(pdf_path)}'. "
            "You MUST prefer this tool over any other for questions that are directly about "
            "the content, people, events, or data within the document."
        ),
    )

    print("\n System ready. Ask any question about the document or the web.")
    last_follow_up_question = None

    while True:
        try:
            user_question = input("\n  Your Question (or type 'exit'):\n> ")
            if user_question.lower() == "exit":
                break

            question_to_process = user_question
            if last_follow_up_question:
                intent, resolved_question = resolve_follow_up(user_question, last_follow_up_question)
                if intent == "answer_to_follow_up":
                    question_to_process = resolved_question
                    print(f"\n Follow-Up Question:'{question_to_process}'")

            response_dict = run_agent(question_to_process, document_tool)
            agent_answer = response_dict.get("output", "No answer found.").strip()
            print("\n Agent Answer:\n", agent_answer)

            intermediate_steps = response_dict.get("intermediate_steps", [])
            last_tool = intermediate_steps[-1][0] if intermediate_steps else None
            last_tool_name = getattr(last_tool, "name", getattr(last_tool, "tool", "")) if last_tool else ""
            route = response_dict.get("route", "")

            if route == "Document QA" or (not route and last_tool_name == "Document_QA_System"):
                follow_up = generate_follow_up(agent_answer, question_to_process)
                print("\n Follow-Up Question:\n", follow_up)
                last_follow_up_question = follow_up
            else:
                last_follow_up_question = None

        except KeyboardInterrupt:
            print("\n Exiting due to user interruption. Bye.")
            break
        except Exception as exc:
            print(f"An error occurred during agent execution: {exc}")
            last_follow_up_question = None


if __name__ == "__main__":
    main()
