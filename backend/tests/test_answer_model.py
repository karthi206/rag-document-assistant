"""The app can answer with Groq or a local model; errors are shown, not hidden."""
import asyncio

import langchain_groq
import pytest
from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel
from langchain_ollama import OllamaLLM

import app.pipeline as pipeline

CHUNK = Document(page_content="text", metadata={"source": "a.pdf", "page": 0})


class Reranker:
    def predict(self, pairs):
        return [1.0] * len(pairs)


@pytest.fixture(autouse=True)
def stubs(monkeypatch):
    monkeypatch.setattr(pipeline, "_llm", None)
    monkeypatch.setattr(pipeline, "hybrid_search", lambda *a, **k: [CHUNK])
    monkeypatch.setattr(pipeline, "get_reranker", Reranker)


def answer():
    async def run():
        return "".join([c async for c in pipeline.stream_answer("q", [])])

    return asyncio.run(run())


def test_groq_streams_plain_text(monkeypatch):
    monkeypatch.setattr(pipeline, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(pipeline, "GROQ_API_KEY", "test-key")
    monkeypatch.setattr(langchain_groq, "ChatGroq", lambda **k: FakeListChatModel(responses=["hello"]))
    assert answer().startswith("hello|||SOURCES|||")


def test_missing_key_is_explained(monkeypatch):
    monkeypatch.setattr(pipeline, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(pipeline, "GROQ_API_KEY", "")
    assert "GROQ_API_KEY is missing" in answer()


def test_local_model_can_still_be_chosen(monkeypatch):
    monkeypatch.setattr(pipeline, "LLM_PROVIDER", "ollama")
    assert isinstance(pipeline.get_llm(), OllamaLLM)
