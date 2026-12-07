import json
import logging
from collections.abc import AsyncIterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.graph import RAGState, rag_graph
from app.retrieval import hybrid_search
from app.schemas import ChatRequest, ChatResponse, SearchResult

log = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])


def _initial_state(req: ChatRequest) -> RAGState:
    return {
        "question": req.question,
        "history": [m.model_dump() for m in req.history],
        "collection": req.collection,
        "document_ids": [str(d) for d in req.document_ids or []],
    }


def _response(state: dict) -> dict:
    return {
        "answer": state.get("answer", ""),
        "citations": state.get("citations", []),
        "search_query": state.get("search_query"),
        "retrieval_attempts": state.get("attempts"),
    }


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Run the full LangGraph pipeline and return a cited answer."""
    final = await rag_graph.ainvoke(_initial_state(req))
    return _response(final)


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _chunk_text(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return content or ""


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Server-Sent Events: `step` (graph progress), `token` (answer tokens),
    `done` (final answer + citations) or `error`."""

    async def events() -> AsyncIterator[str]:
        final: dict = {}
        try:
            async for mode, chunk in rag_graph.astream(
                _initial_state(req), stream_mode=["messages", "updates"]
            ):
                if mode == "messages":
                    msg, meta = chunk
                    if meta.get("langgraph_node") == "generate":
                        text = _chunk_text(msg.content)
                        if text:
                            yield _sse("token", {"text": text})
                else:  # "updates": {node_name: state_delta}
                    for node, delta in chunk.items():
                        final.update(delta or {})
                        yield _sse("step", {"node": node})
            yield _sse("done", _response(final))
        except Exception as exc:  # noqa: BLE001
            log.exception("Streaming chat failed")
            yield _sse("error", {"detail": str(exc)})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/search", response_model=list[SearchResult])
async def search(req: ChatRequest):
    """Raw hybrid retrieval with no LLM involved; useful for debugging relevance."""
    results = await hybrid_search(req.question, req.collection, req.document_ids)
    return [r.to_dict() for r in results]
