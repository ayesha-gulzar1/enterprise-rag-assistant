"""Document parsing -> page-aware chunking -> embedding -> pgvector storage."""

import io
import logging
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import delete, update

from app.config import get_settings
from app.db import Chunk, Document, SessionLocal
from app.llm import get_embedder

log = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".markdown", ".csv", ".json", ".html"}


@dataclass
class Page:
    number: int | None  # 1-based page number when the format has pages
    text: str


@dataclass
class ChunkData:
    index: int
    page: int | None
    content: str
    metadata: dict = field(default_factory=dict)


class UnsupportedFileType(ValueError):
    pass


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def parse_document(filename: str, data: bytes) -> list[Page]:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileType(f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [Page(i + 1, p.extract_text() or "") for i, p in enumerate(reader.pages)]

    if ext == ".docx":
        import docx

        d = docx.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return [Page(None, "\n".join(parts))]

    text = data.decode("utf-8", errors="replace")
    if ext == ".html":
        text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", text, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
    return [Page(None, text)]


def _clean(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def chunk_pages(pages: list[Page], chunk_size: int, chunk_overlap: int) -> list[ChunkData]:
    """Split per page so every chunk keeps an accurate page number for citations."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[ChunkData] = []
    for page in pages:
        text = _clean(page.text)
        if not text:
            continue
        for piece in splitter.split_text(text):
            if piece.strip():
                chunks.append(ChunkData(index=len(chunks), page=page.number, content=piece.strip()))
    return chunks


# ---------------------------------------------------------------------------
# Pipeline (runs as a background task)
# ---------------------------------------------------------------------------
async def ingest_document(document_id: uuid.UUID, path: Path) -> None:
    s = get_settings()
    try:
        async with SessionLocal() as session:
            doc = await session.get(Document, document_id)
            if doc is None:
                return
            filename, collection = doc.filename, doc.collection

        pages = parse_document(filename, path.read_bytes())
        chunks = chunk_pages(pages, s.chunk_size, s.chunk_overlap)
        if not chunks:
            raise ValueError("No extractable text found (is this a scanned PDF without OCR?)")

        embedder = await get_embedder()
        # Prefix the title so chunks carry document context into the embedding.
        vectors = await embedder.embed([f"{filename}\n\n{c.content}" for c in chunks], task="document")

        async with SessionLocal() as session, session.begin():
            await session.execute(delete(Chunk).where(Chunk.document_id == document_id))
            session.add_all(
                Chunk(
                    document_id=document_id,
                    collection=collection,
                    chunk_index=c.index,
                    page=c.page,
                    content=c.content,
                    metadata_={"filename": filename, **c.metadata},
                    embedding=v,
                )
                for c, v in zip(chunks, vectors, strict=True)
            )
            await session.execute(
                update(Document)
                .where(Document.id == document_id)
                .values(
                    status="ready",
                    error=None,
                    num_chunks=len(chunks),
                    num_pages=sum(1 for p in pages if p.number is not None) or None,
                )
            )
        log.info("Ingested %s: %d chunks", filename, len(chunks))
    except Exception as exc:  # noqa: BLE001 - surface any failure on the document row
        log.exception("Ingestion failed for %s", document_id)
        async with SessionLocal() as session, session.begin():
            await session.execute(
                update(Document)
                .where(Document.id == document_id)
                .values(status="failed", error=str(exc)[:2000])
            )
