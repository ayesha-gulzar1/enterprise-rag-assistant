import hashlib
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db import Document, get_session
from app.ingestion import SUPPORTED_EXTENSIONS, ingest_document
from app.schemas import DocumentOut

router = APIRouter(prefix="/documents", tags=["documents"])


def _stored_path(doc: Document) -> Path:
    return Path(get_settings().upload_dir) / f"{doc.id}{Path(doc.filename).suffix.lower()}"


@router.post("", response_model=list[DocumentOut], status_code=202)
async def upload_documents(
    background: BackgroundTasks,
    files: list[UploadFile] = File(...),
    collection: str = Form("default"),
    session: AsyncSession = Depends(get_session),
):
    """Upload one or more files. Ingestion (parse → chunk → embed) runs in the
    background; poll `GET /documents/{id}` until `status` is `ready`."""
    s = get_settings()
    upload_dir = Path(s.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = s.max_upload_mb * 1024 * 1024

    out: list[Document] = []
    for f in files:
        name = Path(f.filename or "upload").name
        if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(415, f"{name}: unsupported type. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
        data = await f.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"{name}: exceeds {s.max_upload_mb} MB")
        if not data:
            raise HTTPException(400, f"{name}: empty file")

        sha = hashlib.sha256(data).hexdigest()
        existing = await session.scalar(
            select(Document).where(Document.collection == collection, Document.sha256 == sha)
        )
        if existing and existing.status != "failed":
            out.append(existing)  # idempotent: identical file already indexed
            continue

        doc = existing or Document(
            id=uuid.uuid4(), collection=collection, sha256=sha, filename=name, size_bytes=len(data)
        )
        doc.filename, doc.content_type, doc.status, doc.error = name, f.content_type, "processing", None
        session.add(doc)
        await session.commit()

        path = _stored_path(doc)
        path.write_bytes(data)
        background.add_task(ingest_document, doc.id, path)
        out.append(doc)
    return out


@router.get("", response_model=list[DocumentOut])
async def list_documents(
    collection: str = Query("default"), session: AsyncSession = Depends(get_session)
):
    rows = await session.scalars(
        select(Document).where(Document.collection == collection).order_by(Document.created_at.desc())
    )
    return list(rows)


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(document_id: uuid.UUID, session: AsyncSession = Depends(get_session)):
    doc = await session.get(Document, document_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    return doc


@router.get("/{document_id}/file")
async def download_document(document_id: uuid.UUID, session: AsyncSession = Depends(get_session)):
    """Original file, so citations can link straight to the source (PDFs: append #page=N)."""
    doc = await session.get(Document, document_id)
    if not doc or not _stored_path(doc).exists():
        raise HTTPException(404, "Document not found")
    return FileResponse(
        _stored_path(doc),
        media_type=doc.content_type or "application/octet-stream",
        filename=doc.filename,
        content_disposition_type="inline",
    )


@router.delete("/{document_id}", status_code=204)
async def delete_document(document_id: uuid.UUID, session: AsyncSession = Depends(get_session)):
    doc = await session.get(Document, document_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    _stored_path(doc).unlink(missing_ok=True)
    await session.delete(doc)  # chunks cascade
    await session.commit()
