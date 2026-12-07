import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    collection: str
    filename: str
    content_type: str | None
    size_bytes: int
    status: str
    error: str | None
    num_pages: int | None
    num_chunks: int
    created_at: datetime


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[ChatMessage] = Field(default_factory=list)
    collection: str = "default"
    document_ids: list[uuid.UUID] | None = Field(
        default=None, description="Restrict the search to these documents"
    )


class Citation(BaseModel):
    source_id: int
    document_id: str
    filename: str
    page: int | None
    chunk_id: str
    snippet: str
    score: float | None = None


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    search_query: str | None = None
    retrieval_attempts: int | None = None


class SearchResult(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page: int | None
    chunk_index: int
    content: str
    score: float
