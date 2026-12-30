"""Tests that disconnecting or closing a chat stream stops LLM generation.

Run from backend/:  python -m pytest tests/test_cancellation.py -v
"""
import asyncio

from langchain_core.documents import Document

import app.main as main
import app.pipeline as pipeline

CHUNK = Document(page_content="The Varo K2 holds 1.4 litres.", metadata={"source": "k2.pdf", "page": 0})


class FakeDB:
    pass


class SlowLLM:
    def __init__(self):
        self.generated = 0
        self.closed = False

    async def astream(self, prompt):
        try:
            for i in range(20):
                self.generated += 1
                yield f"tok{i} "
                await asyncio.sleep(0.02)
        finally:
            self.closed = True


def _stub_pipeline(monkeypatch, llm):
    monkeypatch.setattr(pipeline, "_db", FakeDB())
    monkeypatch.setattr(pipeline, "hybrid_search", lambda *a, **k: [CHUNK])
    monkeypatch.setattr(pipeline, "get_reranker", lambda: type("R", (), {"predict": lambda self, p: [1.0] * len(p)})())
    monkeypatch.setattr(pipeline, "get_llm", lambda: llm)


def test_closing_stream_answer_stops_llm_generation(monkeypatch):
    llm = SlowLLM()
    _stub_pipeline(monkeypatch, llm)

    async def run():
        gen = pipeline.stream_answer("How much water?", [])
        first = await anext(gen)
        assert first == "tok0 "
        await gen.aclose()
        await asyncio.sleep(0.05)

    asyncio.run(run())
    assert llm.closed is True
    assert llm.generated == 1


def test_http_client_disconnect_stops_llm_generation(monkeypatch):
    """Simulate an ASGI client disconnecting after receiving the first body chunk."""
    llm = SlowLLM()
    _stub_pipeline(monkeypatch, llm)

    async def run():
        body_sent = False
        disconnect_event = asyncio.Event()
        received = []

        async def receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {
                    "type": "http.request",
                    "body": b'{"query": "How much water?", "history": []}',
                    "more_body": False,
                }
            await disconnect_event.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body" and message.get("body"):
                received.append(message["body"])
                if len(received) == 1:
                    disconnect_event.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/chat",
            "raw_path": b"/api/chat",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "server": ("127.0.0.1", 8000),
        }

        await main.app(scope, receive, send)
        await asyncio.sleep(0.05)
        return received

    received = asyncio.run(run())
    assert received == [b"tok0 "]
    assert llm.closed is True
    assert llm.generated <= 2
