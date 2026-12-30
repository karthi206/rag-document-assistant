"""Source boxes must be hidden when the answer is a refusal (from gate OR LLM).

Run from backend/:  python -m pytest tests/test_refusal_sources.py -v
"""
import asyncio
import os

from langchain_core.documents import Document

import app.pipeline as pipeline

CHUNK = Document(page_content="The Varo K2 holds 1.4 litres.", metadata={"source": "k2.pdf", "page": 0})
REFUSAL = "I cannot find the answer in the provided documents."


class Reranker:
    def predict(self, pairs):
        return [5.0] * len(pairs)  # passes MIN_RERANK_SCORE so the LLM itself runs


class RefusingLLM:
    async def astream(self, prompt):
        yield "I cannot find "
        yield "the answer in the provided documents."


class AnsweringLLM:
    async def astream(self, prompt):
        yield "1.4 litres."


def _ask(monkeypatch, llm):
    monkeypatch.setattr(pipeline, "hybrid_search", lambda *a, **k: [CHUNK])
    monkeypatch.setattr(pipeline, "get_reranker", Reranker)
    monkeypatch.setattr(pipeline, "get_llm", lambda: llm)

    async def run():
        return "".join([c async for c in pipeline.stream_answer("What colour is the Varo K2?", [])])

    return asyncio.run(run())


def test_llm_refusal_omits_sources_marker(monkeypatch):
    out = _ask(monkeypatch, RefusingLLM())
    assert "cannot find" in out.lower()
    assert "|||SOURCES|||" not in out


def test_normal_answer_still_includes_sources_marker(monkeypatch):
    out = _ask(monkeypatch, AnsweringLLM())
    assert "1.4 litres." in out
    assert "|||SOURCES|||k2.pdf" in out


def test_frontend_hides_sources_on_refusal():
    index_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "frontend", "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        html = f.read()
    assert "isRefusal" in html and "cannot find" in html.lower()
class PartialLLM:
    async def astream(self, prompt):
        yield "It holds 1.4 litres. I cannot find the colour in the documents."


def test_partial_answer_keeps_sources(monkeypatch):
    assert "|||SOURCES|||k2.pdf" in _ask(monkeypatch, PartialLLM())