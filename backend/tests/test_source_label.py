"""The reranker and the LLM must both see which file each chunk came from.

Run from backend/:  python -m pytest tests -v
"""
import asyncio

from langchain_core.documents import Document

import app.pipeline as pipeline

CHUNK = Document(page_content="The main gate closes at 9:30.",
                 metadata={"source": "north_hostel.pdf", "page": 0})


class Reranker:
    def predict(self, pairs):
        self.pairs = pairs
        return [1.0] * len(pairs)


class LLM:
    async def astream(self, prompt):
        self.prompt = prompt
        yield "ok"


def test_reranker_sees_file_name(monkeypatch):
    reranker = Reranker()
    monkeypatch.setattr(pipeline, "get_reranker", lambda: reranker)
    ranked = pipeline.rerank("north hostel gate", [CHUNK])
    assert "[From: north hostel]" in reranker.pairs[0][1]
    assert ranked[0][0].page_content == CHUNK.page_content  # stored text is unchanged


def test_prompt_shows_file_name(monkeypatch):
    llm = LLM()
    monkeypatch.setattr(pipeline, "get_reranker", Reranker)
    monkeypatch.setattr(pipeline, "get_llm", lambda: llm)
    monkeypatch.setattr(pipeline, "hybrid_search", lambda *a, **k: [CHUNK])

    async def run():
        return [c async for c in pipeline.stream_answer("north hostel gate", [])]

    asyncio.run(run())
    assert "[From: north hostel]\nThe main gate" in llm.prompt
