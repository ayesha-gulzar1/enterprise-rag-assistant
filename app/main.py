import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import text

from app.api import chat, documents
from app.api.deps import require_api_key
from app.config import get_settings
from app.db import engine, init_db

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    await init_db()
    yield
    await engine.dispose()


settings = get_settings()
app = FastAPI(
    title="Enterprise RAG Assistant",
    version="1.0.0",
    description="Document Q&A with hybrid pgvector search, a LangGraph agent and source citations.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

api_deps = [Depends(require_api_key)]
app.include_router(documents.router, prefix="/api", dependencies=api_deps)
app.include_router(chat.router, prefix="/api", dependencies=api_deps)


@app.get("/health", tags=["ops"])
async def health():
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
    return {"status": "ok", "provider": settings.llm_provider}


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(STATIC_DIR / "index.html")
