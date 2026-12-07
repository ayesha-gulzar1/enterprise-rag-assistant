"""LangGraph RAG workflow.

    START
      │
  contextualize ── turns a follow-up question into a standalone search query
      │
   retrieve ◄──────────────┐   hybrid pgvector + full-text search
      │                    │
    grade                  │   LLM keeps only passages that help answer
      │                    │
  ┌───┴──────────┬─────────┴─┐
  generate   rewrite_query   no_answer
  (cited)    (retry search)  (refuse instead of hallucinating)
"""

import logging
import re
import uuid
from typing import Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.config import get_settings
from app.llm import get_chat_model
from app.retrieval import hybrid_search

log = logging.getLogger(__name__)

NO_ANSWER = (
    "I couldn't find information about that in the uploaded documents. "
    "Try rephrasing the question or uploading a document that covers it."
)


class RAGState(TypedDict, total=False):
    # inputs
    question: str
    history: list[dict]  # [{"role": "user"|"assistant", "content": str}]
    collection: str
    document_ids: list[str]
    # working state
    search_query: str
    attempts: int
    documents: list[dict]  # retrieved candidates
    relevant: list[dict]  # after grading; each has a 1-based "source_id"
    # outputs
    answer: str
    citations: list[dict]


# ---------------------------------------------------------------------------
# Prompts & structured outputs
# ---------------------------------------------------------------------------
CONTEXTUALIZE_PROMPT = """Given the conversation and a follow-up question, rewrite the \
follow-up as a standalone search query that contains all needed context. \
Return ONLY the query text."""

REWRITE_PROMPT = """A document search for the user's question returned nothing relevant. \
Write ONE alternative search query using different wording, synonyms or likely \
domain terminology. Return ONLY the query text."""

GENERATE_PROMPT = """You are an enterprise knowledge assistant. Answer the question using \
ONLY the numbered sources below.

Rules:
- Cite every factual claim with the source number in square brackets, e.g. [1] or [2][3].
- Only cite sources that actually support the claim.
- If the sources do not contain the answer, say so plainly. Never invent facts.
- Be concise and well structured; use bullet points for lists.

Sources:
{sources}"""

GRADE_PROMPT = """You are grading search results for relevance to a question. \
Return the numbers of every passage that contains information useful for answering \
it (even partially). Return an empty list if none are useful."""


class GradeResult(BaseModel):
    relevant_ids: list[int] = Field(description="Numbers of the passages that are relevant")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def extract_citation_ids(answer: str) -> list[int]:
    """Return cited source numbers in order of first appearance."""
    seen: list[int] = []
    for group in _CITE_RE.findall(answer):
        for n in group.split(","):
            i = int(n.strip())
            if i not in seen:
                seen.append(i)
    return seen


def build_citations(answer: str, sources: list[dict]) -> list[dict]:
    """Map [n] markers back to their source chunks; drop hallucinated numbers."""
    by_id = {s["source_id"]: s for s in sources}
    citations = []
    for i in extract_citation_ids(answer):
        src = by_id.get(i)
        if src is None:
            continue
        citations.append(
            {
                "source_id": i,
                "document_id": src["document_id"],
                "filename": src["filename"],
                "page": src["page"],
                "chunk_id": src["chunk_id"],
                "snippet": src["content"][:400],
                "score": src.get("score"),
            }
        )
    return citations


def format_sources(sources: list[dict]) -> str:
    blocks = []
    for s in sources:
        loc = f", page {s['page']}" if s.get("page") else ""
        blocks.append(f"[{s['source_id']}] ({s['filename']}{loc})\n{s['content']}")
    return "\n\n---\n\n".join(blocks)


def _history_messages(history: list[dict] | None, limit: int = 8) -> list[BaseMessage]:
    msgs: list[BaseMessage] = []
    for m in (history or [])[-limit:]:
        cls = HumanMessage if m.get("role") == "user" else AIMessage
        msgs.append(cls(content=m.get("content", "")))
    return msgs


def _text(msg: BaseMessage) -> str:
    c = msg.content
    if isinstance(c, list):  # some providers return content parts
        c = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return str(c).strip()


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
async def contextualize(state: RAGState) -> RAGState:
    question = state["question"]
    if not state.get("history"):
        return {"search_query": question, "attempts": 0}
    msg = await get_chat_model().ainvoke(
        [
            SystemMessage(CONTEXTUALIZE_PROMPT),
            *_history_messages(state["history"]),
            HumanMessage(f"Follow-up question: {question}"),
        ]
    )
    return {"search_query": _text(msg) or question, "attempts": 0}


async def retrieve(state: RAGState) -> RAGState:
    doc_ids = [uuid.UUID(d) for d in state.get("document_ids") or []] or None
    results = await hybrid_search(
        state["search_query"], collection=state.get("collection", "default"), document_ids=doc_ids
    )
    return {"documents": [r.to_dict() for r in results], "attempts": state.get("attempts", 0) + 1}


async def grade(state: RAGState) -> RAGState:
    docs = state.get("documents", [])
    if not docs:
        return {"relevant": []}

    passages = "\n\n".join(f"<passage id={i}>\n{d['content']}\n</passage>" for i, d in enumerate(docs, 1))
    try:
        grader = get_chat_model().with_structured_output(GradeResult)
        result: GradeResult = await grader.ainvoke(
            [
                SystemMessage(GRADE_PROMPT),
                HumanMessage(f"Question: {state['question']}\n\n{passages}"),
            ]
        )
        keep = {i for i in result.relevant_ids if 1 <= i <= len(docs)}
    except Exception:  # noqa: BLE001 - grading is an optimisation; fail open
        log.warning("Relevance grading failed; keeping all passages", exc_info=True)
        keep = set(range(1, len(docs) + 1))

    relevant = [d for i, d in enumerate(docs, 1) if i in keep]
    return {"relevant": [{**d, "source_id": n} for n, d in enumerate(relevant, 1)]}


async def rewrite_query(state: RAGState) -> RAGState:
    msg = await get_chat_model().ainvoke(
        [
            SystemMessage(REWRITE_PROMPT),
            HumanMessage(f"Question: {state['question']}\nPrevious query: {state['search_query']}"),
        ]
    )
    return {"search_query": _text(msg) or state["search_query"]}


async def generate(state: RAGState) -> RAGState:
    sources = state["relevant"]
    msg = await get_chat_model().ainvoke(
        [
            SystemMessage(GENERATE_PROMPT.format(sources=format_sources(sources))),
            *_history_messages(state.get("history")),
            HumanMessage(state["question"]),
        ]
    )
    answer = _text(msg)
    return {"answer": answer, "citations": build_citations(answer, sources)}


async def no_answer(state: RAGState) -> RAGState:
    return {"answer": NO_ANSWER, "citations": []}


def route_after_grade(state: RAGState) -> Literal["generate", "rewrite_query", "no_answer"]:
    if state.get("relevant"):
        return "generate"
    if state.get("attempts", 0) < get_settings().max_retrieval_attempts:
        return "rewrite_query"
    return "no_answer"


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def build_graph():
    g = StateGraph(RAGState)
    g.add_node("contextualize", contextualize)
    g.add_node("retrieve", retrieve)
    g.add_node("grade", grade)
    g.add_node("rewrite_query", rewrite_query)
    g.add_node("generate", generate)
    g.add_node("no_answer", no_answer)

    g.add_edge(START, "contextualize")
    g.add_edge("contextualize", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", route_after_grade)
    g.add_edge("rewrite_query", "retrieve")
    g.add_edge("generate", END)
    g.add_edge("no_answer", END)
    return g.compile()


rag_graph = build_graph()
