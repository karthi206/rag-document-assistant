"""
config.py — Centralized configuration for the FastAPI RAG backend.
All values can be overridden via environment variables or a .env file.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─── Offline mode (on by default) ─────────────────────────────
# Stops the model libraries and tracing from contacting the internet.
# Run download_models.py once first. This module must be imported before
# the Hugging Face libraries, which app/__init__.py takes care of.
OFFLINE = os.getenv("OFFLINE", "true").strip().lower() == "true"
if OFFLINE:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # Chroma

# ─── Paths ────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_vs_dir = os.getenv("VECTORSTORE_DIR", "vectorstore")
VECTORSTORE_DIR = _vs_dir if os.path.isabs(_vs_dir) else os.path.join(BASE_DIR, _vs_dir)

_docs_dir = os.getenv("DOCUMENTS_DIR", "documents")
DOCUMENTS_DIR = _docs_dir if os.path.isabs(_docs_dir) else os.path.join(BASE_DIR, _docs_dir)

# ─── Model settings ───────────────────────────────────────────
# Which model writes the answers:
#   "groq"   - Groq's cloud API (needs GROQ_API_KEY and internet)
#   "ollama" - a local model, nothing leaves this computer
# Search and reranking run locally either way.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()
GROQ_MODEL   = os.getenv("GROQ_MODEL",   "openai/gpt-oss-20b")
MODEL_NAME   = os.getenv("MODEL_NAME",   "phi3")  # used by ollama
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
EMBED_MODEL  = os.getenv("EMBED_MODEL",  "all-MiniLM-L6-v2")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
OLLAMA_BASE  = os.getenv("OLLAMA_BASE",  "http://localhost:11434")

# ─── Prompts ────────────────────────────────────────────────────
# Which prompt file (in app/prompts/) to use. Change this to try a new
# prompt without touching any pipeline code — just add a new file like
# qa_prompt_v2.txt and point this at it.
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "qa_prompt_v1")

# ─── RAG hyper-parameters ─────────────────────────────────────
MAX_HISTORY_TURNS    = int(os.getenv("MAX_HISTORY_TURNS",    "5"))
CHUNK_SIZE           = int(os.getenv("CHUNK_SIZE",           "300"))
CHUNK_OVERLAP        = int(os.getenv("CHUNK_OVERLAP",        "50"))
# Final number of chunks handed to the LLM after reranking.
K_RETRIEVE           = int(os.getenv("K_RETRIEVE",           "4"))
# Wider candidate pool pulled from hybrid_search before reranking narrows
# it down to K_RETRIEVE — gives the cross-encoder more to choose from.
K_RETRIEVE_CANDIDATES = int(os.getenv("K_RETRIEVE_CANDIDATES", "15"))

# ─── Request limits ───────────────────────────────────────────
MAX_UPLOAD_MB           = int(os.getenv("MAX_UPLOAD_MB",           "10"))     # per file
MAX_FILES               = int(os.getenv("MAX_FILES",               "5"))      # per upload
MAX_QUERY_CHARS         = int(os.getenv("MAX_QUERY_CHARS",         "2000"))
MAX_HISTORY_MESSAGES    = int(os.getenv("MAX_HISTORY_MESSAGES",    "20"))     # entries in history
MAX_HISTORY_MSG_CHARS   = int(os.getenv("MAX_HISTORY_MSG_CHARS",   "4000"))   # per message
MAX_HISTORY_TOTAL_CHARS = int(os.getenv("MAX_HISTORY_TOTAL_CHARS", "20000"))  # combined history
RATE_LIMIT_REQUESTS     = int(os.getenv("RATE_LIMIT_REQUESTS",     "20"))     # per window
RATE_LIMIT_WINDOW_S     = int(os.getenv("RATE_LIMIT_WINDOW_S",     "60"))     # seconds

# ─── CORS ─────────────────────────────────────────────────────
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",")

# Ensure storage directories exist
os.makedirs(VECTORSTORE_DIR, exist_ok=True)
os.makedirs(DOCUMENTS_DIR,   exist_ok=True)