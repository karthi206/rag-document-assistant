"""Offline mode is on by default, and answering does not freeze the server."""
import asyncio
import time

from huggingface_hub import constants
from langchain_core.documents import Document

import app.config as config
import app.pipeline as pipeline

CHUNK = Document(page_content="text", metadata={"source": "a.pdf", "page": 0})


class SlowReranker:
    def predict(self, pairs):
        time.sleep(0.5)  # stands in for heavy CPU work
        return [1.0] * len(pairs)


class LLM:
    async def astream(self, prompt):
        for token in ("a", "b"):
            yield token


def test_offline_by_default():
    assert config.OFFLINE
    assert constants.HF_HUB_OFFLINE


def test_server_stays_responsive_while_searching(monkeypatch):
    monkeypatch.setattr(pipeline, "hybrid_search", lambda *a, **k: [CHUNK])
    monkeypatch.setattr(pipeline, "get_reranker", SlowReranker)
    monkeypatch.setattr(pipeline, "get_llm", LLM)

    async def run():
        ticks = 0

        async def other_requests():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.02)
                ticks += 1

        other = asyncio.create_task(other_requests())
        answer = "".join([c async for c in pipeline.stream_answer("q", [])])
        other.cancel()
        return answer, ticks

    answer, ticks = asyncio.run(run())
    assert answer.startswith("ab|||SOURCES|||")
    assert ticks >= 10
