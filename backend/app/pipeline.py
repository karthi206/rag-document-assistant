"""
pipeline.py — Modular RAG core for the FastAPI backend.

Responsibilities:
  - Load / cache embedding model, reranker, and LLM once at startup
  - Bootstrap Chroma vectorstore and BM25 index from disk
  - ingest_documents() — chunk + embed + store new PDFs
  - hybrid_search()    — Chroma vector + BM25 keyword fusion
  - rerank()           — cross-encoder re-scoring
  - stream_answer()    — async generator yielding LLM tokens

Note on tracing: stream_answer / hybrid_search / rerank are wrapped in
@traceable so LangSmith records a "rag_query" run per query. This isn't
just observability — the optional check_regression.py reads these traces
(filtering by name="rag_query") and the "answered" / "best_rerank_score"
metadata tagged below. Tracing is off in offline mode.
"""

import asyncio
import hashlib
import os
import re
import threading
import logging
from typing import AsyncGenerator, List, Tuple, Optional

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document as LCDoc
from langchain_core.output_parsers import StrOutputParser
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from app.config import (
    VECTORSTORE_DIR, EMBED_MODEL, RERANK_MODEL,
    MODEL_NAME, LLM_PROVIDER, GROQ_MODEL, GROQ_API_KEY, OLLAMA_BASE, K_RETRIEVE, K_RETRIEVE_CANDIDATES,
    CHUNK_SIZE, CHUNK_OVERLAP, MAX_HISTORY_TURNS, PROMPT_VERSION,
)

logger = logging.getLogger(__name__)

PROMPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")

# Below this score, we don't trust the search results enough to let the
# AI answer. Tuned on dev questions only (eval/tune_threshold.py):
# -6.0 eliminates false refusals on valid follow-ups/ambiguous queries
# while still blocking clearly off-topic queries before calling the LLM.
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "-6.0"))


REFUSAL_MESSAGE = "I cannot find the answer in the provided documents."


def is_refusal(text: str) -> bool:
    said = (text or "").strip().strip('"').lower().rstrip(".")
    return said == REFUSAL_MESSAGE.lower().rstrip(".")

def load_prompt_template() -> str:
    """Reads the active prompt file from disk (see app/prompts/)."""
    path = os.path.join(PROMPTS_DIR, f"{PROMPT_VERSION}.txt")
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ─────────────────────────────────────────────────────────────────
# Singleton state (module-level, protected by a lock for thread safety)
# ─────────────────────────────────────────────────────────────────
_lock = threading.Lock()

_embeddings: Optional[HuggingFaceEmbeddings] = None
_reranker:   Optional[CrossEncoder]          = None
_llm                                          = None
_db:         Optional[Chroma]                = None
_bm25:       Optional[BM25Okapi]             = None
_splits:     List[LCDoc]                     = []
_ingested_sources: set                       = set()


# ─────────────────────────────────────────────────────────────────
# Lazy model loaders
# ─────────────────────────────────────────────────────────────────
def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        logger.info("Loading embedding model: %s", EMBED_MODEL)
        _embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return _embeddings


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        logger.info("Loading cross-encoder reranker: %s", RERANK_MODEL)
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


MODEL_ERROR = "The answer model failed:"


def active_model() -> str:
    return GROQ_MODEL if LLM_PROVIDER == "groq" else MODEL_NAME


def get_llm():
    """The answer model. Either provider's astream() yields plain strings."""
    global _llm
    if _llm is None:
        if LLM_PROVIDER == "groq":
            if not GROQ_API_KEY:
                raise RuntimeError("GROQ_API_KEY is missing from backend/.env")
            from langchain_groq import ChatGroq
            _llm = ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0) | StrOutputParser()
        elif LLM_PROVIDER == "ollama":
            _llm = OllamaLLM(model=MODEL_NAME, base_url=OLLAMA_BASE)
        else:
            raise RuntimeError("LLM_PROVIDER must be 'groq' or 'ollama'")
        logger.info("Answer model: %s (%s)", active_model(), LLM_PROVIDER)
    return _llm


# ─────────────────────────────────────────────────────────────────
# Bootstrap — load existing vectorstore + BM25 from disk on startup
# ─────────────────────────────────────────────────────────────────
def bootstrap() -> None:
    """Called once at server startup to load persisted data."""
    global _db, _bm25, _splits, _ingested_sources

    if os.path.exists(VECTORSTORE_DIR) and os.listdir(VECTORSTORE_DIR):
        try:
            logger.info("Bootstrapping vectorstore from disk: %s", VECTORSTORE_DIR)
            _db = Chroma(
                persist_directory=VECTORSTORE_DIR,
                embedding_function=get_embeddings()
            )
            stored = _db.get()
            if stored and stored.get("documents"):
                docs_text = stored["documents"]
                metas     = stored.get("metadatas") or [{}] * len(docs_text)
                _splits   = [LCDoc(page_content=t, metadata=m) for t, m in zip(docs_text, metas)]
                tokenized = [re.findall(r"\w+", t.lower()) for t in docs_text]
                _bm25     = BM25Okapi(tokenized)

                # Populate set of already-ingested filenames
                for m in metas:
                    src = m.get("source")
                    if src:
                        _ingested_sources.add(src)

                logger.info("Bootstrapped %d chunks from disk.", len(_splits))
        except Exception as exc:
            logger.warning("Could not load existing vectorstore: %s", exc)
    else:
        logger.info("No existing vectorstore found. Ready for first upload.")


# ─────────────────────────────────────────────────────────────────
# Ingestion
# ─────────────────────────────────────────────────────────────────
def ingest_documents(file_paths: List[Tuple[str, str]]) -> dict:
    """
    Ingest a list of (temp_file_path, original_filename) pairs.

    Duplicates are detected by file content. A changed file with a name that
    is already indexed replaces the old version.
    Returns summary dict with counts.
    """
    global _db, _bm25, _splits, _ingested_sources

    loaded, skipped, failed = [], [], []
    new_splits, replaced = [], []
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    with _lock:
        known_hashes = {d.metadata.get("file_hash") for d in _splits}

        for temp_path, original_name in file_paths:
            try:
                with open(temp_path, "rb") as f:
                    file_hash = hashlib.sha256(f.read()).hexdigest()
                # Same content as something indexed, or a repeat within this upload.
                if file_hash in known_hashes or original_name in loaded:
                    skipped.append(original_name)
                    continue

                docs = PyPDFLoader(temp_path).load()
                for doc in docs:
                    doc.metadata["source"]    = original_name
                    doc.metadata["file_hash"] = file_hash
                chunks = splitter.split_documents(docs)
                if not chunks:  # no readable text, so keep any old version
                    failed.append(original_name)
                    continue
            except Exception as exc:
                logger.error("Failed to load %s: %s", original_name, exc)
                failed.append(original_name)
                continue

            known_hashes.add(file_hash)
            new_splits.extend(chunks)
            loaded.append(original_name)
            if original_name in _ingested_sources:
                replaced.append(original_name)

        if not new_splits:
            return {"loaded": loaded, "skipped": skipped, "failed": failed, "chunks": 0}

        if _db is None:
            _db = Chroma(persist_directory=VECTORSTORE_DIR, embedding_function=get_embeddings())

        old_ids = []
        for name in replaced:
            old_ids.extend(_db.get(where={"source": name})["ids"])

        # Add the new version before removing the old, so a failure loses nothing.
        _db.add_documents(new_splits)
        if old_ids:
            _db.delete(ids=old_ids)

        _splits = [d for d in _splits if d.metadata.get("source") not in replaced] + new_splits
        _bm25   = BM25Okapi([re.findall(r"\w+", d.page_content.lower()) for d in _splits])
        _ingested_sources.update(loaded)

        return {
            "loaded":   loaded,
            "skipped":  skipped,
            "failed":   failed,
            "replaced": replaced,
            "chunks":   len(new_splits),
            "total_chunks": len(_splits),
        }


# ─────────────────────────────────────────────────────────────────
# Hybrid search
# ─────────────────────────────────────────────────────────────────
@traceable(name="hybrid_search", run_type="retriever")
def hybrid_search(query: str, k: int = K_RETRIEVE_CANDIDATES) -> List[LCDoc]:
    """
    Combines dense vector similarity (Chroma) with sparse keyword
    matching (BM25) and deduplicates. Returns up to k unique chunks —
    callers that want a wide candidate pool for reranking should pass
    K_RETRIEVE_CANDIDATES (the default); rerank() narrows it further.
    """
    if _db is None:
        return []

    retriever      = _db.as_retriever(search_kwargs={"k": k})
    vector_results = retriever.invoke(query)

    tokenized_query = re.findall(r"\w+", query.lower())
    if not tokenized_query or _bm25 is None:
        return vector_results[:k]

    bm25_scores = _bm25.get_scores(tokenized_query)
    # Only chunks that share at least one word with the query count as keyword hits.
    matching = [
        i for i in range(len(_splits))
        if any(token in _bm25.doc_freqs[i] for token in tokenized_query)
    ]
    matching.sort(key=lambda i: bm25_scores[i], reverse=True)
    keyword_results = [_splits[i] for i in matching[:k]]

    return reciprocal_rank_fusion([vector_results, keyword_results])[:k]


def reciprocal_rank_fusion(result_lists: List[List[LCDoc]], c: int = 60) -> List[LCDoc]:
    """
    Merge ranked lists. Each chunk scores 1 / (c + rank) in every list it
    appears in, so neither search can crowd out the other.
    """
    scores, docs = {}, {}
    for results in result_lists:
        for rank, doc in enumerate(results, start=1):
            key = (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content)
            docs.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (c + rank)

    return [docs[key] for key in sorted(scores, key=scores.get, reverse=True)]


# ─────────────────────────────────────────────────────────────────
# Re-ranking
# ─────────────────────────────────────────────────────────────────
def with_source(doc: LCDoc) -> str:
    """Chunk text with its file name, which may be the only clue to its subject."""
    name = os.path.splitext(doc.metadata.get("source", "document"))[0]
    return f"[From: {name.replace('_', ' ')}]\n{doc.page_content}"


@traceable(name="rerank", run_type="chain")
def rerank(query: str, docs: List[LCDoc], top_k: int = K_RETRIEVE) -> List[Tuple[LCDoc, float]]:
    """Returns (doc, score) pairs, best first, so callers can check confidence."""
    if not docs:
        return []
    reranker = get_reranker()
    pairs    = [(query, with_source(doc)) for doc in docs]
    scores   = reranker.predict(pairs)
    ranked   = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


# ─────────────────────────────────────────────────────────────────
# LLM streaming answer generator
# ─────────────────────────────────────────────────────────────────
def _retrieve(query: str):
    """Candidates, then the best few. Locked so an upload or delete can't run midway."""
    with _lock:
        raw_docs = hybrid_search(query, k=K_RETRIEVE_CANDIDATES)   # wide candidate pool
        ranked   = rerank(query, raw_docs, top_k=K_RETRIEVE)       # narrow down for the LLM
    return raw_docs, ranked


@traceable(name="rag_query", run_type="chain")
async def stream_answer(query: str, history: List[Tuple[str, str]]) -> AsyncGenerator[str, None]:
    # Search and reranking are CPU work, so they run in a worker thread
    # to keep the server responsive.
    raw_docs, ranked = await asyncio.to_thread(_retrieve, query)

    # ── Real citation enforcement ──────────────────────────────
    # If nothing came back, or even our best match scored too low to trust,
    # refuse to answer instead of letting the AI guess. This does not rely
    # on the AI "choosing" to follow instructions.
    best_score = ranked[0][1] if ranked else None
    answered   = bool(ranked) and not (best_score is not None and best_score < MIN_RERANK_SCORE)

    docs = [doc for doc, _ in ranked]

    sources = set()
    for doc in docs:
        page   = doc.metadata.get("page")
        source = doc.metadata.get("source", "document")
        if page is not None:
            sources.add(f"{source} — Page {int(page) + 1}")

    # Tag this trace with RAG-specific metadata LangSmith wouldn't know
    # about automatically — this is what lets check_regression.py compute
    # "answer rate" (% of queries actually answered vs refused).
    run = get_current_run_tree()
    if run is not None:
        run.extra = run.extra or {}
        run.extra["metadata"] = {
            **(run.extra.get("metadata") or {}),
            "answered":             answered,
            "best_rerank_score":    float(best_score) if best_score is not None else None,
            "num_chunks_retrieved": len(raw_docs),
            "num_sources_cited":    len(sources),
        }

    if not answered:
        logger.info(
            "Refusing to answer — best match score %s below threshold %s",
            best_score, MIN_RERANK_SCORE
        )
        yield REFUSAL_MESSAGE
        return

    context = "\n\n".join(with_source(doc) for doc in docs)

    recent_history = history[-(MAX_HISTORY_TURNS * 2):]
    history_text   = "".join(f"{r}: {m}\n" for r, m in recent_history)

    prompt = load_prompt_template().format(
        max_history_turns=MAX_HISTORY_TURNS,
        history_text=history_text,
        context=context,
        query=query,
    )

    # Async streaming: other requests are served between tokens, and a
    # disconnected client cancels generation.
    parts = []
    try:
        async for chunk in get_llm().astream(prompt):
            if chunk:
                parts.append(chunk)
                yield chunk
    except Exception as exc:
        logger.error("Answer model failed: %s", exc)
        yield f"{MODEL_ERROR} {str(exc)[:200]}"
        return

    # Hide sources when the answer model itself refuses.
    full_answer = "".join(parts)
    if is_refusal(full_answer):
        if run is not None:
            run.extra["metadata"]["answered"] = False
            run.extra["metadata"]["num_sources_cited"] = 0
        return

    # After streaming completes, yield a special sources marker
    if sources:
        sources_str = "|||SOURCES|||" + "|||".join(sorted(sources))
        yield sources_str


# ─────────────────────────────────────────────────────────────────
# Status helpers
# ─────────────────────────────────────────────────────────────────
def get_status() -> dict:
    import urllib.request, json as _json

    ollama_ok     = False
    ollama_models = []
    try:
        r    = urllib.request.urlopen(f"{OLLAMA_BASE}/api/tags", timeout=3)
        data = _json.loads(r.read())
        ollama_models = [m["name"] for m in data.get("models", [])]
        ollama_ok = True
    except Exception:
        pass

    return {
        "ollama":         ollama_ok,
        "ollama_models":  ollama_models,
        "active_model":   active_model(),
        "embed_model":    EMBED_MODEL,
        "rerank_model":   RERANK_MODEL,
        "chunks_indexed": len(_splits),
        "documents":      sorted(_ingested_sources),
        "vectorstore":    VECTORSTORE_DIR,
        "k_retrieve":     K_RETRIEVE,
        "chunk_size":     CHUNK_SIZE,
        "chunk_overlap":  CHUNK_OVERLAP,
    }


# ─────────────────────────────────────────────────────────────────
# Clear vectorstore
# ─────────────────────────────────────────────────────────────────
def clear_vectorstore() -> None:
    """
    Deletes the Chroma collection via its own API (which safely closes
    its internal HNSW index) instead of deleting files on disk directly.
    Avoids Windows file-lock issues entirely.

    Raises if the delete fails, leaving the in-memory state unchanged.
    """
    global _db, _bm25, _splits, _ingested_sources

    with _lock:
        db = _db
        # Saved data can exist even if it was never loaded into memory.
        if db is None and os.path.exists(VECTORSTORE_DIR) and os.listdir(VECTORSTORE_DIR):
            db = Chroma(persist_directory=VECTORSTORE_DIR, embedding_function=get_embeddings())
        if db is not None:
            db.delete_collection()

        _db               = None
        _bm25             = None
        _splits           = []
        _ingested_sources = set()
