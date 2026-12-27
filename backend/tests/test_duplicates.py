"""Duplicates are detected by file content, using a real temporary Chroma store.

Run from backend/:  python -m pytest tests/test_duplicates.py -v
"""
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

import app.pipeline as pipeline


class FakeLoader:
    """Treats the file's text as the content of a one-page PDF."""

    def __init__(self, path):
        self.path = path

    def load(self):
        with open(self.path, encoding="utf-8") as f:
            return [Document(page_content=f.read(), metadata={"page": 0})]


def forget():
    """Drop in-memory state, as a server restart would."""
    pipeline._db = pipeline._bm25 = None
    pipeline._splits, pipeline._ingested_sources = [], set()


@pytest.fixture
def upload(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "VECTORSTORE_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(pipeline, "PyPDFLoader", FakeLoader)
    monkeypatch.setattr(pipeline, "get_embeddings", lambda: DeterministicFakeEmbedding(size=32))
    forget()

    def run(*files):
        pairs = []
        for number, (name, text) in enumerate(files):
            path = tmp_path / f"upload{number}"
            path.write_text(text, encoding="utf-8")
            pairs.append((str(path), name))
        return pipeline.ingest_documents(pairs)

    yield run
    forget()


def stored():
    data = pipeline._db.get()
    return sorted(zip((m["source"] for m in data["metadatas"]), data["documents"]))


def test_same_file_twice_is_skipped(upload):
    upload(("a.pdf", "old text"))
    assert upload(("a.pdf", "old text"))["skipped"] == ["a.pdf"]
    assert stored() == [("a.pdf", "old text")]


def test_same_content_under_new_name_is_skipped(upload):
    upload(("a.pdf", "old text"))
    assert upload(("copy.pdf", "old text"))["skipped"] == ["copy.pdf"]
    assert stored() == [("a.pdf", "old text")]


def test_duplicates_in_one_upload_are_stored_once(upload):
    result = upload(("a.pdf", "old text"), ("copy.pdf", "old text"))
    assert result["skipped"] == ["copy.pdf"]
    assert stored() == [("a.pdf", "old text")]


def test_changed_file_replaces_the_old_version(upload):
    upload(("a.pdf", "old text"), ("b.pdf", "other text"))
    assert upload(("a.pdf", "new text"))["loaded"] == ["a.pdf"]
    assert stored() == [("a.pdf", "new text"), ("b.pdf", "other text")]
    assert sorted(d.page_content for d in pipeline._splits) == ["new text", "other text"]


def test_unreadable_new_version_keeps_the_old_one(upload):
    upload(("a.pdf", "old text"))
    assert upload(("a.pdf", "   "))["failed"] == ["a.pdf"]
    assert stored() == [("a.pdf", "old text")]


def test_still_detected_after_restart(upload):
    upload(("a.pdf", "old text"))
    forget()
    pipeline.bootstrap()
    assert upload(("copy.pdf", "old text"))["skipped"] == ["copy.pdf"]
