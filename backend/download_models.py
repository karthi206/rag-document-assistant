"""Run once with internet access, so the app can then work offline.

    python download_models.py
"""
import os

os.environ["OFFLINE"] = "false"

from app.config import EMBED_MODEL, MODEL_NAME, RERANK_MODEL  # noqa: E402
from app.pipeline import get_embeddings, get_reranker  # noqa: E402

print(f"Downloading {EMBED_MODEL} ...")
get_embeddings()
print(f"Downloading {RERANK_MODEL} ...")
get_reranker()
print(f"Done. Also get the answer model once:  ollama pull {MODEL_NAME}")
