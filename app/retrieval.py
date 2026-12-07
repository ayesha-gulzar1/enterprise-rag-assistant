"""Hybrid retrieval: pgvector cosine similarity + Postgres full-text search,
merged with Reciprocal Rank Fusion (RRF)."""

import uuid
from dataclasses import asdict, dataclass

from sqlalchemy import Text, cast, func, select

from app.config import get_settings
from app.db import Chunk, Document, SessionLocal
from app.llm import get_embedder


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    filename: str
    page: int | None
    chunk_index: int
    content: str
    score: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 60) -> dict[str, float]:
    """score(d) = sum over lists of 1 / (k + rank(d)). Rank is 1-based."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


def _base_query(collection: str, document_ids: list[uuid.UUID] | None):
    q = (
        select(
            Chunk.id,
            Chunk.document_id,
            Chunk.page,
            Chunk.chunk_index,
            Chunk.content,
            Document.filename,
        )
        .join(Document, Document.id == Chunk.document_id)
        .where(Chunk.collection == collection, Document.status == "ready")
    )
    if document_ids:
        q = q.where(Chunk.document_id.in_(document_ids))
    return q


async def hybrid_search(
    query: str,
    collection: str = "default",
    document_ids: list[uuid.UUID] | None = None,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    s = get_settings()
    top_k = top_k or s.top_k
    embedder = await get_embedder()
    qvec = await embedder.embed_query(query)

    async with SessionLocal() as session:
        vec_rows = (
            await session.execute(
                _base_query(collection, document_ids)
                .order_by(Chunk.embedding.cosine_distance(qvec))
                .limit(s.candidate_k)
            )
        ).all()

        # OR the stemmed terms: questions are long, and AND-ing every word would
        # rarely match. ts_rank_cd still favours passages that contain more of them.
        tsq = func.to_tsquery(
            "english", func.replace(cast(func.plainto_tsquery("english", query), Text), "&", "|")
        )
        kw_rows = (
            await session.execute(
                _base_query(collection, document_ids)
                .where(Chunk.tsv.op("@@")(tsq))
                .order_by(func.ts_rank_cd(Chunk.tsv, tsq).desc())
                .limit(s.candidate_k)
            )
        ).all()

    by_id: dict[str, RetrievedChunk] = {}
    for row in [*vec_rows, *kw_rows]:
        cid = str(row.id)
        by_id.setdefault(
            cid,
            RetrievedChunk(
                chunk_id=cid,
                document_id=str(row.document_id),
                filename=row.filename,
                page=row.page,
                chunk_index=row.chunk_index,
                content=row.content,
            ),
        )

    fused = reciprocal_rank_fusion([[str(r.id) for r in vec_rows], [str(r.id) for r in kw_rows]])
    ranked = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    results = []
    for cid, score in ranked:
        item = by_id[cid]
        item.score = round(score, 5)
        results.append(item)
    return results
