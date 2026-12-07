# Enterprise RAG Assistant

Ask questions about your company's documents and get answers that **cite the exact file and page** they came from.

**Stack:** Python · FastAPI · LangGraph · PostgreSQL + pgvector · OpenAI or Gemini (switch with one env var)

## Features

- **Document upload**: PDF, DOCX, TXT, MD, CSV and HTML. Files are parsed, chunked page by page, embedded and indexed in the background. Uploading the same file twice is detected by SHA-256 and skipped.
- **Hybrid retrieval**: pgvector cosine similarity (HNSW index) combined with Postgres full-text search, merged with Reciprocal Rank Fusion. Semantic search finds paraphrases; keyword search finds exact terms such as product codes and policy numbers.
- **Agentic RAG with LangGraph**: the workflow rewrites follow-up questions, grades retrieved passages for relevance, retries with a reformulated query when nothing relevant comes back, and refuses to answer rather than hallucinate.
- **Verified citations**: answers carry `[n]` markers that map to the file, page and passage. Citation numbers that point to no real source are dropped.
- **Streaming**: Server-Sent Events send graph progress (`Searching documents…`, `Checking relevance…`) and then the answer token by token.
- **Enterprise features**: collections for multi-tenancy, filtering by document, optional API-key auth, per-document ingestion status and errors, and a link from each citation to the original file at the cited page.
- **Provider-agnostic**: OpenAI or Gemini for both chat and embeddings, with the embedding dimension fixed at 1536 so the vector schema stays the same.

## Architecture

```mermaid
flowchart LR
    U[Web UI / API client] -->|upload| API[FastAPI]
    API -->|background task| ING[Parse → chunk per page → embed]
    ING --> PG[(Postgres<br/>pgvector + tsvector)]
    U -->|question| API --> G

    subgraph G[LangGraph workflow]
      C[contextualize] --> R[retrieve<br/>hybrid + RRF] --> GR[grade]
      GR -->|relevant| GEN[generate<br/>with citations]
      GR -->|none, retry| RW[rewrite_query] --> R
      GR -->|none, give up| NA[no_answer]
    end
    R <--> PG
```

| Node | What it does |
|---|---|
| `contextualize` | Turns "what about for contractors?" into a standalone query, using the chat history |
| `retrieve` | Runs a vector search and a keyword search, then fuses the two rankings with RRF |
| `grade` | One structured-output LLM call keeps only the passages that help answer the question. If it fails, all passages are kept |
| `rewrite_query` | Rewords the search with synonyms and domain terms (at most `MAX_RETRIEVAL_ATTEMPTS` searches in total) |
| `generate` | Answers only from numbered sources, then checks each `[n]` against the real chunks |
| `no_answer` | Returns an honest "not found in your documents" |

## Quick start

### Option A: Docker (everything)

```bash
cp .env.example .env          # add OPENAI_API_KEY or set LLM_PROVIDER=gemini + GOOGLE_API_KEY
docker compose up --build
open http://localhost:8000    # UI;  API docs at http://localhost:8000/docs
```

### Option B: local Python, Postgres in Docker

```bash
docker compose up -d db
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your API key
uvicorn app.main:app --reload
```

(Using a local Postgres instead? Install pgvector first, e.g. `brew install pgvector`, then create a `rag` database and point `DATABASE_URL` at it.)

### Tests

```bash
pytest -q
```

The tests need no database and no API keys. They cover parsing, page-aware chunking, rank fusion, citation mapping, routing, and the **full LangGraph run** with a fake LLM and fake retriever: an answered question, and the retry-then-refuse path.

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/documents` | Multipart upload (`files`, optional `collection`). Returns `202` with status `processing` |
| `GET` | `/api/documents?collection=` | List documents with their status, chunk counts and errors |
| `GET` | `/api/documents/{id}` | Ingestion status of one document |
| `GET` | `/api/documents/{id}/file` | The original file (citations link to `#page=N`) |
| `DELETE` | `/api/documents/{id}` | Delete the file, its chunks and its embeddings |
| `POST` | `/api/chat` | `{question, history?, collection?, document_ids?}` → `{answer, citations[]}` |
| `POST` | `/api/chat/stream` | The same over SSE: `step`, `token`, `done` and `error` events |
| `POST` | `/api/search` | Raw hybrid retrieval with no LLM, for debugging relevance |
| `GET` | `/health` | Database liveness and the active provider |

```bash
curl -F "files=@handbook.pdf" localhost:8000/api/documents
curl -s localhost:8000/api/chat -H 'Content-Type: application/json' \
  -d '{"question": "How many vacation days do new employees get?"}' | jq
```

```json
{
  "answer": "New employees receive 20 days of PTO per year, rising to 25 after three years [1]. Unused days can be carried over up to 5 days [2].",
  "citations": [
    {"source_id": 1, "filename": "handbook.pdf", "page": 12, "snippet": "Full-time employees accrue…"},
    {"source_id": 2, "filename": "handbook.pdf", "page": 13, "snippet": "Carry-over is capped at…"}
  ],
  "search_query": "How many vacation days do new employees get?",
  "retrieval_attempts": 1
}
```

## Configuration

All settings are environment variables (see [app/config.py](app/config.py)).

| Variable | Default | |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `gemini` |
| `OPENAI_CHAT_MODEL` / `GEMINI_CHAT_MODEL` | `gpt-4.1-mini` / `gemini-2.5-flash` | |
| `OPENAI_EMBEDDING_MODEL` / `GEMINI_EMBEDDING_MODEL` | `text-embedding-3-small` / `gemini-embedding-001` | |
| `EMBEDDING_DIM` | `1536` | Changing it requires re-creating the `chunks` table |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Characters |
| `TOP_K` / `CANDIDATE_K` | `6` / `20` | Final passages and candidates per retriever |
| `MAX_RETRIEVAL_ATTEMPTS` | `2` | Searches before giving up |
| `API_KEY` | unset | When set, `/api/*` requires the `X-API-Key` header |

> Switching provider changes the embedding space, so re-upload your documents after switching (or use a separate database).

## Design decisions

- **Postgres instead of a dedicated vector DB.** Documents, metadata, full-text and vectors live in one transactional store: deletes cascade, filters are plain SQL, and there is one fewer service to run.
- **Chunking per page**, so every chunk keeps an accurate page number for its citation.
- **The filename is prepended before embedding**, which gives each chunk document context and improves recall on generic passages.
- **Grading in a single batched LLM call** instead of one call per chunk, which cuts cost and latency by about 6×.
- **Citations are checked after generation.** The model numbers its sources and the server keeps only numbers that map to a real chunk.

## Project structure

```
app/
  main.py          FastAPI app, auth, static UI
  config.py        Settings (pydantic-settings)
  db.py            SQLAlchemy models, pgvector HNSW + GIN indexes
  llm.py           OpenAI / Gemini chat + embedding factory
  ingestion.py     Parse → chunk → embed → store
  retrieval.py     Hybrid search + Reciprocal Rank Fusion
  graph.py         LangGraph workflow, prompts, citation checks
  api/             documents.py, chat.py, deps.py
static/index.html  Single-file chat UI with clickable citations
tests/             Unit and graph tests (no external services)
```

## Roadmap

- OCR for scanned PDFs (e.g. `unstructured` or Document AI)
- Cross-encoder reranking (Cohere Rerank or `bge-reranker`)
- Evaluation harness (RAGAS: faithfulness, answer relevance, context precision)
- Conversation persistence with a LangGraph Postgres checkpointer
- Row-level access control per user/group, Alembic migrations, OpenTelemetry tracing
