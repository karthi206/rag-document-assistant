"""
main.py — FastAPI application entry point.

Endpoints:
  GET  /api/status       — Health check (Ollama, vectorstore stats)
  GET  /api/documents    — List all ingested documents
  POST /api/upload       — Upload one or more PDFs for ingestion
  POST /api/chat         — Send a query and stream the response (SSE)
  DELETE /api/documents  — Clear all vectorstore data
"""

import os
import tempfile
import logging
import math
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

import app.pipeline as pipeline
from app.config import (
    CORS_ORIGINS,
    MAX_FILES,
    MAX_HISTORY_MESSAGES,
    MAX_HISTORY_MSG_CHARS,
    MAX_HISTORY_TOTAL_CHARS,
    MAX_QUERY_CHARS,
    MAX_UPLOAD_MB,
    RATE_LIMIT_REQUESTS,
    RATE_LIMIT_WINDOW_S,
)

# ─────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────
# Lifespan — replaces deprecated @app.on_event("startup")
# ─────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    logger.info("Server startup: bootstrapping RAG pipeline…")
    pipeline.bootstrap()
    logger.info("Bootstrap complete.")
    yield


# ─────────────────────────────────────────────────────────────────
# App init
# ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG Document Assistant API",
    description="Production-grade RAG backend: Hybrid BM25 + Chroma, Cross-Encoder reranking, Ollama LLM streaming.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────
# Simple in-memory rate limiter (localhost single-user defense)
# ─────────────────────────────────────────────────────────────────
_rate_lock = threading.Lock()
_rate_buckets: dict[str, deque] = {}


def reset_rate_limits() -> None:
    with _rate_lock:
        _rate_buckets.clear()


def _check_rate_limit(http_request: Request) -> None:
    limit = RATE_LIMIT_REQUESTS
    window = RATE_LIMIT_WINDOW_S
    if limit <= 0 or window <= 0:
        return
    key = http_request.client.host if http_request.client else "local"
    now = time.monotonic()
    cutoff = now - window
    with _rate_lock:
        bucket = _rate_buckets.setdefault(key, deque())
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = max(1, math.ceil(bucket[0] + window - now))
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({limit} requests per {window}s). Please wait {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )
        bucket.append(now)


# ─────────────────────────────────────────────────────────────────
# Schema models
# ─────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    query:   str = Field(max_length=MAX_QUERY_CHARS)
    history: List[List[str]] = []  # [["user", "..."], ["assistant", "..."]]

    @field_validator("history")
    @classmethod
    def validate_history(cls, value: List[List[str]]) -> List[List[str]]:
        if len(value) > MAX_HISTORY_MESSAGES:
            raise ValueError(f"history cannot exceed {MAX_HISTORY_MESSAGES} messages.")
        total_chars = 0
        for entry in value:
            if len(entry) != 2:
                raise ValueError("each history entry must be [role, text].")
            role, text = entry
            if len(text) > MAX_HISTORY_MSG_CHARS:
                raise ValueError(f"history message exceeds {MAX_HISTORY_MSG_CHARS} characters.")
            total_chars += len(role) + len(text)
        if total_chars > MAX_HISTORY_TOTAL_CHARS:
            raise ValueError(f"total history exceeds {MAX_HISTORY_TOTAL_CHARS} characters.")
        return value


# ─────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────
@app.get("/api/status")
def get_status():
    """Returns system health: Ollama connectivity, model names, chunk counts."""
    return pipeline.get_status()


@app.get("/api/documents")
def list_documents():
    """Returns list of all ingested document filenames."""
    status = pipeline.get_status()
    return {"documents": status["documents"], "total_chunks": status["chunks_indexed"]}


@app.delete("/api/documents")
def clear_documents():
    """Clears the vectorstore and resets the pipeline state."""
    try:
        pipeline.clear_vectorstore()
        return {"message": "Vectorstore cleared successfully."}
    except Exception as exc:
        logger.exception("Failed to clear documents")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/upload")
async def upload_documents(http_request: Request, files: List[UploadFile] = File(...)):
    """
    Accept one or more PDF uploads, ingest them into the RAG pipeline,
    and return a summary of the operation.
    """
    _check_rate_limit(http_request)
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=400, detail=f"Upload at most {MAX_FILES} files at a time.")

    # Check every file before processing any of them.
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    pdfs = []
    for uploaded in files:
        if not uploaded.filename.lower().endswith(".pdf"):
            continue
        content = await uploaded.read(max_bytes + 1)  # never read more than the limit
        if len(content) > max_bytes:
            raise HTTPException(status_code=413,
                                detail=f"{uploaded.filename} is larger than {MAX_UPLOAD_MB} MB.")
        if b"%PDF-" not in content[:1024]:
            raise HTTPException(status_code=400, detail=f"{uploaded.filename} is not a PDF file.")
        pdfs.append((uploaded.filename, content))

    temp_pairs = []
    cleanup    = []

    for filename, content in pdfs:
        try:
            tf = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            tf.write(content)
            tf.close()
            temp_pairs.append((tf.name, filename))
            cleanup.append(tf.name)
        except Exception as exc:
            logger.error("Error saving upload %s: %s", filename, exc)

    if not temp_pairs:
        raise HTTPException(status_code=400, detail="No valid PDF files found in the upload.")

    try:
        result = await run_in_threadpool(pipeline.ingest_documents, temp_pairs)
    finally:
        for path in cleanup:
            try:
                os.unlink(path)
            except Exception:
                pass

    return result


@app.post("/api/chat")
async def chat(request: ChatRequest, http_request: Request):
    """
    Accepts a query and conversation history, runs the full RAG pipeline,
    and streams the LLM answer back as plain text chunks.
    Sources are appended as a special marker at the end of the stream.
    """
    _check_rate_limit(http_request)
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    if pipeline._db is None:
        raise HTTPException(
            status_code=400,
            detail="No documents ingested yet. Please upload PDFs first."
        )

    history_pairs = [tuple(pair) for pair in request.history if len(pair) == 2]

    async def token_stream():
        try:
            async for chunk in pipeline.stream_answer(request.query, history_pairs):
                yield chunk
        except Exception as exc:
            logger.error("Streaming error: %s", exc)
            yield f"\n\n⚠️ Error: {exc}"

    return StreamingResponse(
        token_stream(),
        media_type="text/plain",
        headers={"X-Content-Type-Options": "nosniff"},
    )


# ─────────────────────────────────────────────────────────────────
# Root
# ─────────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return {"message": "RAG Document Assistant API v2.0 — see /docs for Swagger UI"}