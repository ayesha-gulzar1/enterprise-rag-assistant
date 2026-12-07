"""Provider abstraction: one switch (LLM_PROVIDER) selects Gemini or OpenAI
for both chat and embeddings."""

import asyncio
from functools import lru_cache
from typing import Literal

from langchain_core.language_models import BaseChatModel

from app.config import get_settings

TaskType = Literal["document", "query"]


@lru_cache
def get_chat_model() -> BaseChatModel:
    s = get_settings()
    if s.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=s.openai_chat_model, api_key=s.openai_api_key, temperature=s.temperature)

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=s.gemini_chat_model, google_api_key=s.google_api_key, temperature=s.temperature
    )


class Embedder:
    """Thin async wrapper over the provider SDKs.

    Uses the native SDKs (not LangChain) so we can pin the output dimension and,
    for Gemini, pass the retrieval task type, which measurably improves recall.
    """

    def __init__(self) -> None:
        self.s = get_settings()
        if self.s.llm_provider == "openai":
            from openai import AsyncOpenAI

            self._openai = AsyncOpenAI(api_key=self.s.openai_api_key)
        else:
            from google import genai

            self._genai = genai.Client(api_key=self.s.google_api_key)

    async def embed(self, texts: list[str], task: TaskType = "document") -> list[list[float]]:
        out: list[list[float]] = []
        bs = self.s.embed_batch_size
        for i in range(0, len(texts), bs):
            out.extend(await self._embed_batch(texts[i : i + bs], task))
        return out

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed([text], task="query"))[0]

    async def _embed_batch(self, batch: list[str], task: TaskType) -> list[list[float]]:
        if self.s.llm_provider == "openai":
            resp = await self._openai.embeddings.create(
                model=self.s.openai_embedding_model, input=batch, dimensions=self.s.embedding_dim
            )
            return [d.embedding for d in resp.data]

        from google.genai import types

        resp = await self._genai.aio.models.embed_content(
            model=self.s.gemini_embedding_model,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT" if task == "document" else "RETRIEVAL_QUERY",
                output_dimensionality=self.s.embedding_dim,
            ),
        )
        return [list(e.values) for e in resp.embeddings]


_embedder: Embedder | None = None
_lock = asyncio.Lock()


async def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        async with _lock:
            if _embedder is None:
                _embedder = Embedder()
    return _embedder
