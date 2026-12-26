"""Bad or oversized requests are refused before reaching the pipeline.

Run from backend/:  python -m pytest tests/test_upload_limits.py -v
"""
import pytest
from fastapi.testclient import TestClient

import app.main as main

PDF = b"%PDF-1.4 small test file"


@pytest.fixture
def client(monkeypatch):
    ingested = []
    monkeypatch.setattr(main.pipeline, "ingest_documents",
                        lambda pairs: ingested.extend(n for _, n in pairs) or {"loaded": ingested})
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 1)
    monkeypatch.setattr(main, "MAX_FILES", 2)
    test_client = TestClient(main.app)
    test_client.ingested = ingested
    return test_client


def upload(client, *files):
    return client.post("/api/upload",
                       files=[("files", (name, data, "application/pdf")) for name, data in files])


def test_normal_pdf_is_accepted(client):
    assert upload(client, ("a.pdf", PDF)).status_code == 200
    assert client.ingested == ["a.pdf"]


def test_too_large_file_is_refused(client):
    assert upload(client, ("big.pdf", PDF + b"0" * 1024 * 1024)).status_code == 413
    assert client.ingested == []


def test_too_many_files_are_refused(client):
    assert upload(client, ("a.pdf", PDF), ("b.pdf", PDF), ("c.pdf", PDF)).status_code == 400
    assert client.ingested == []


def test_renamed_non_pdf_is_refused(client):
    assert upload(client, ("fake.pdf", b"just text")).status_code == 400
    assert client.ingested == []


def test_very_long_question_is_refused(client):
    assert client.post("/api/chat", json={"query": "x" * 5000}).status_code == 422
