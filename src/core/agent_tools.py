"""Document-first tool router supporting Document QA, Web Search, and Document + Web comparison."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from ddgs import DDGS
from langchain.tools import tool
from pydantic import BaseModel, Field

from src.config.llm import fast_llm, llm


@tool
def web_search(query: str) -> str:
    """Search the web using DuckDuckGo for current events or general knowledge outside the document."""
    try:
        results = DDGS().text(query, max_results=5)
        if not results:
            return "No web search results found."
        return "\n".join(
            f"- {r.get('title', '')}: {r.get('body', '')} ({r.get('href', '')})"
            for r in results
        )
    except Exception as exc:
        return f"Web search failed: {exc}"


class RouteDecision(BaseModel):
    route: Literal["document", "web", "hybrid"] = Field(
        description=(
            "'document': questions answered from the uploaded PDF (including typos/ambiguous doc phrasing); "
            "'web': live external/real-world queries unrelated to the PDF (today's date, time, weather, news, sports, prices); "
            "'hybrid': questions comparing the PDF's rules/content against current rules, updates, or post-document changes."
        )
    )
    web_query: str = Field(
        default="",
        description="Focused search query for web search when route is 'web' or 'hybrid'.",
    )


_router_llm = fast_llm.with_structured_output(RouteDecision)


def _classify_route(query: str, document_tool) -> RouteDecision:
    """Classify query into document-only, web-only, or hybrid document+web comparison."""
    now_str = datetime.now().strftime("%A, %B %d, %Y")
    prompt = (
        f"Current date: {now_str}.\n"
        f"Active document tool: `{document_tool.name}` — {document_tool.description}\n\n"
        "Classify the user's query into one route:\n"
        "- `document`: Default for questions about the uploaded document's facts, parties, code, sections, holdings, numbers, or even typo-heavy queries about companies/topics inside the document (e.g., 'how many lies didit he google copied form'). Also use `document` if asking what 'the Court' or the PDF says about the Copyright Act.\n"
        "- `web`: ONLY when asking for live/real-world info completely independent of the PDF — such as today's date, current time, current weather, today's news, live sports scores, or current stock prices (even if phrased with typos like 'okk tell tell the today date').\n"
        "- `hybrid`: When the user explicitly asks whether the laws/rules/facts in THIS PDF still apply today, differ from current rules, or changed since the document was written (e.g., 'can the laws of this pdf differ from current rules?').\n\n"
        f"User Query: {query}"
    )
    try:
        return _router_llm.invoke(prompt)
    except Exception:
        return RouteDecision(route="document", web_query="")


def run_agent(query: str, document_tool) -> dict:
    """Route queries across Document QA, live Web Search, or Hybrid Document + Web synthesis."""
    decision = _classify_route(query, document_tool)
    now_context = datetime.now().strftime("%A, %B %d, %Y, %I:%M %p")

    if decision.route == "web":
        search_query = decision.web_query.strip() or query
        raw_search = web_search.invoke(search_query)
        synthesis_prompt = (
            f"Current local date and time: {now_context}\n"
            f"Answer the user's question clearly and concisely: '{query}'.\n"
            "If the user asked for today's date or time, use the current local date and time above.\n"
            f"Web search results:\n{raw_search}"
        )
        synthesized = llm.invoke(synthesis_prompt).content.strip()
        return {
            "output": synthesized,
            "route": "Web search",
            "intermediate_steps": [(web_search, raw_search)],
        }

    if decision.route == "hybrid":
        doc_output = document_tool.run(query)
        search_query = decision.web_query.strip() or (
            f"{query} current law changes {doc_output[:160]}"
        )
        raw_search = web_search.invoke(search_query)
        synthesis_prompt = (
            f"Current local date: {now_context}\n"
            f"User question: {query}\n\n"
            "Provide a clear, well-structured answer in two parts:\n"
            "1. **What the document states** — grounded strictly in the Document QA Findings below (keep its [Page X] citations).\n"
            "2. **Current rules / post-document updates** — grounded strictly in the Web Search Context below. "
            "If the web search context is insufficient or failed, say so explicitly rather than guessing.\n\n"
            f"Document QA Findings:\n{doc_output}\n\n"
            f"Web Search Context:\n{raw_search}"
        )
        synthesized = llm.invoke(synthesis_prompt).content.strip()
        return {
            "output": synthesized,
            "route": "Document + Web",
            "intermediate_steps": [(document_tool, doc_output), (web_search, raw_search)],
        }

    output = document_tool.run(query)
    return {
        "output": output,
        "route": "Document QA",
        "intermediate_steps": [(document_tool, output)],
    }
