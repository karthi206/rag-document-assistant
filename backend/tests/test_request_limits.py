"""Tests for bounded chat history and simple in-memory rate limiting.

Run from backend/:  python -m pytest tests/test_request_limits.py -v
"""
import pytest
from fastapi.testclient import TestClient

import app.main as main


class FakeDB:
    pass


async def fake_stream(query, history):
    yield "ok"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main.pipeline, "_db", FakeDB())
    monkeypatch.setattr(main.pipeline, "stream_answer", fake_stream)
    monkeypatch.setattr(main, "MAX_HISTORY_MESSAGES", 4)
    monkeypatch.setattr(main, "MAX_HISTORY_MSG_CHARS", 50)
    monkeypatch.setattr(main, "MAX_HISTORY_TOTAL_CHARS", 80)
    monkeypatch.setattr(main, "RATE_LIMIT_REQUESTS", 2)
    monkeypatch.setattr(main, "RATE_LIMIT_WINDOW_S", 60)
    if hasattr(main, "reset_rate_limits"):
        main.reset_rate_limits()
    return TestClient(main.app)


def test_normal_history_is_accepted(client):
    r = client.post("/api/chat", json={"query": "hi", "history": [["user", "hello"], ["assistant", "world"]]})
    assert r.status_code == 200
    assert r.text == "ok"


def test_too_many_history_messages_is_refused(client):
    history = [["user", "a"]] * 5
    assert client.post("/api/chat", json={"query": "hi", "history": history}).status_code == 422


def test_too_long_history_message_is_refused(client):
    history = [["user", "x" * 51]]
    assert client.post("/api/chat", json={"query": "hi", "history": history}).status_code == 422


def test_too_large_total_history_is_refused(client):
    history = [["user", "x" * 45], ["assistant", "y" * 45]]
    assert client.post("/api/chat", json={"query": "hi", "history": history}).status_code == 422


def test_malformed_history_entry_is_refused(client):
    history = [["user", "a", "extra"]]
    assert client.post("/api/chat", json={"query": "hi", "history": history}).status_code == 422


def test_rate_limit_blocks_excess_chat_requests(client):
    assert client.post("/api/chat", json={"query": "1"}).status_code == 200
    assert client.post("/api/chat", json={"query": "2"}).status_code == 200
    r = client.post("/api/chat", json={"query": "3"})
    assert r.status_code == 429
    assert "Retry-After" in r.headers


def test_frontend_trims_history_by_count_and_chars():
    import os
    index_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "frontend", "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        html = f.read()
    assert "trimHistory" in html
    assert "MAX_HISTORY_MSG_CHARS" in html
    assert "MAX_HISTORY_TOTAL_CHARS" in html
