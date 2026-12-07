"""Fast tests: no database or LLM API keys required."""

import pytest
from langchain_core.messages import AIMessage

from app import graph
from app.graph import GradeResult, build_citations, extract_citation_ids, route_after_grade
from app.ingestion import Page, UnsupportedFileType, chunk_pages, parse_document
from app.retrieval import RetrievedChunk, reciprocal_rank_fusion


# --------------------------------------------------------------- ingestion
def test_parse_text_and_reject_unknown():
    pages = parse_document("notes.md", b"# Title\n\nHello world")
    assert pages[0].text.startswith("# Title")
    with pytest.raises(UnsupportedFileType):
        parse_document("virus.exe", b"MZ")


def test_parse_html_strips_tags_and_scripts():
    pages = parse_document("p.html", b"<html><script>evil()</script><p>Policy <b>text</b></p></html>")
    assert "evil" not in pages[0].text and "Policy" in pages[0].text


def test_chunking_preserves_page_numbers():
    pages = [Page(1, "alpha " * 300), Page(2, ""), Page(3, "gamma " * 50)]
    chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=50)
    assert {c.page for c in chunks} == {1, 3}
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(len(c.content) <= 500 for c in chunks)


# --------------------------------------------------------------- retrieval
def test_rrf_rewards_items_found_by_both_retrievers():
    scores = reciprocal_rank_fusion([["a", "b", "c"], ["c", "d"]])
    assert max(scores, key=scores.get) == "c"  # in both lists beats #1 in one
    assert scores["a"] > scores["b"]


# --------------------------------------------------------------- citations
SOURCES = [
    {"source_id": 1, "document_id": "d1", "filename": "hr.pdf", "page": 4, "chunk_id": "c1", "content": "PTO is 25 days."},
    {"source_id": 2, "document_id": "d2", "filename": "it.docx", "page": None, "chunk_id": "c2", "content": "VPN required."},
]


def test_extract_citation_ids_handles_groups_and_order():
    assert extract_citation_ids("A [2]. B [1, 2]. C [2][3].") == [2, 1, 3]


def test_build_citations_drops_hallucinated_sources():
    cites = build_citations("You get 25 days [1]. Also see [7].", SOURCES)
    assert [c["source_id"] for c in cites] == [1]
    assert cites[0]["filename"] == "hr.pdf" and cites[0]["page"] == 4


def test_routing(monkeypatch):
    assert route_after_grade({"relevant": [SOURCES[0]], "attempts": 1}) == "generate"
    assert route_after_grade({"relevant": [], "attempts": 1}) == "rewrite_query"
    assert route_after_grade({"relevant": [], "attempts": 2}) == "no_answer"


# --------------------------------------------------------------- full graph
class FakeLLM:
    """Stands in for ChatOpenAI / ChatGoogleGenerativeAI."""

    def __init__(self, relevant_ids, answer):
        self.relevant_ids, self.answer = relevant_ids, answer

    def with_structured_output(self, _schema):
        outer = self

        class _Structured:
            async def ainvoke(self, _msgs):
                return GradeResult(relevant_ids=outer.relevant_ids)

        return _Structured()

    async def ainvoke(self, _msgs):
        return AIMessage(content=self.answer)


def _fake_search(chunks):
    async def search(query, collection="default", document_ids=None, top_k=None):
        return chunks

    return search


CHUNKS = [
    RetrievedChunk("c1", "d1", "hr.pdf", 4, 0, "Employees get 25 days PTO.", 0.03),
    RetrievedChunk("c2", "d1", "hr.pdf", 9, 5, "Cafeteria opens at 8am.", 0.02),
]


async def test_graph_answers_with_citations(monkeypatch):
    monkeypatch.setattr(graph, "hybrid_search", _fake_search(CHUNKS))
    monkeypatch.setattr(graph, "get_chat_model", lambda: FakeLLM([1], "You get 25 days of PTO [1]."))

    out = await graph.rag_graph.ainvoke({"question": "How much PTO?"})

    assert out["answer"] == "You get 25 days of PTO [1]."
    assert len(out["relevant"]) == 1  # the cafeteria chunk was graded out
    assert out["citations"][0]["page"] == 4


async def test_graph_refuses_when_nothing_relevant(monkeypatch):
    monkeypatch.setattr(graph, "hybrid_search", _fake_search(CHUNKS))
    monkeypatch.setattr(graph, "get_chat_model", lambda: FakeLLM([], "rewritten query"))

    out = await graph.rag_graph.ainvoke({"question": "What is the CEO's salary?"})

    assert out["answer"] == graph.NO_ANSWER
    assert out["attempts"] == 2  # retried once with a rewritten query
    assert out["citations"] == []
