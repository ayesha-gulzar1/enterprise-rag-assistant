from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM provider -------------------------------------------------------
    llm_provider: Literal["openai", "gemini"] = "openai"
    openai_api_key: str | None = None
    google_api_key: str | None = None

    openai_chat_model: str = "gpt-4.1-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    gemini_chat_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"

    # Fixed so the pgvector column / HNSW index stays stable across providers.
    # Both text-embedding-3-* and gemini-embedding-001 support truncation to 1536.
    embedding_dim: int = 1536
    temperature: float = 0.0

    # --- Database -----------------------------------------------------------
    database_url: str = "postgresql+psycopg://rag:rag@localhost:5432/rag"

    # --- Ingestion ----------------------------------------------------------
    upload_dir: str = "data/uploads"
    max_upload_mb: int = 25
    chunk_size: int = 1000
    chunk_overlap: int = 150
    embed_batch_size: int = 64

    # --- Retrieval / graph --------------------------------------------------
    top_k: int = 6
    candidate_k: int = 20  # per-retriever candidates before rank fusion
    max_retrieval_attempts: int = 2

    # --- Security -----------------------------------------------------------
    # When set, every /api request must carry header `X-API-Key: <value>`.
    api_key: str | None = None
    cors_origins: list[str] = ["*"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
