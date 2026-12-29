"""Clearing documents must really delete them, or say that it failed.

Run from backend/:  python -m pytest tests/test_delete.py -v
"""
import pytest
from fastapi.testclient import TestClient
from langchain_chroma import Chroma

import app.main as main
import app.pipeline as pipeline
from tests.test_duplicates import forget, upload  # noqa: F401  (fixture)


def fail(self):
    raise RuntimeError("disk is locked")


def test_cleared_documents_stay_gone_after_restart(upload):
    upload(("a.pdf", "old text"))
    pipeline.clear_vectorstore()
    forget()
    pipeline.bootstrap()
    assert pipeline._splits == []


def test_failed_delete_is_reported_and_state_is_kept(upload, monkeypatch):
    upload(("a.pdf", "old text"))
    monkeypatch.setattr(Chroma, "delete_collection", fail)
    with pytest.raises(RuntimeError):
        pipeline.clear_vectorstore()
    assert pipeline.get_status()["documents"] == ["a.pdf"]
    assert pipeline._db is not None


def test_api_returns_error_when_delete_fails(upload, monkeypatch):
    upload(("a.pdf", "old text"))
    monkeypatch.setattr(Chroma, "delete_collection", fail)
    assert TestClient(main.app).delete("/api/documents").status_code == 500


def test_deletes_saved_data_even_if_not_loaded(upload):
    upload(("a.pdf", "old text"))
    forget()  # for example, loading at startup failed
    pipeline.clear_vectorstore()
    pipeline.bootstrap()
    assert pipeline._splits == []
