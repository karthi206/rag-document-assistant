"""Fast tests for hybrid_search fusion. No Ollama, models or vectorstore needed.

Run from backend/:  python -m pytest tests/test_hybrid_search.py -v
"""
import re

import pytest
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

import app.pipeline as pipeline


def doc(text):
    return Document(page_content=text, metadata={"source": "test.pdf", "page": 0})


DENSE = [doc("cats sleep all day"), doc("dogs run in parks"), doc("birds sing at dawn")]
KEYWORD = doc("error code ZX81 means the fuse has blown")


class FakeDB:
    def __init__(self, results):
        self.results = results

    def as_retriever(self, **_):
        return self

    def invoke(self, _query):
        return list(self.results)


@pytest.fixture
def index(monkeypatch):
    def build(dense, corpus):
        tokens = [re.findall(r"\w+", d.page_content.lower()) for d in corpus]
        monkeypatch.setattr(pipeline, "_db", FakeDB(dense))
        monkeypatch.setattr(pipeline, "_splits", corpus)
        monkeypatch.setattr(pipeline, "_bm25", BM25Okapi(tokens))
    return build


def search(query, k=3):
    return [d.page_content for d in pipeline.hybrid_search(query, k=k)]


def test_keyword_only_match_survives(index):
    index(DENSE, DENSE + [KEYWORD])
    assert KEYWORD.page_content in search("ZX81")


def test_chunk_found_by_both_ranks_first_and_once(index):
    index(DENSE, DENSE + [KEYWORD])
    results = search("birds")
    assert results[0] == "birds sing at dawn"
    assert len(results) == len(set(results)) == 3


def test_no_keyword_match_keeps_dense_order(index):
    index(DENSE, DENSE + [KEYWORD])
    assert search("volcano") == [d.page_content for d in DENSE]


def test_keyword_results_work_when_dense_is_empty(index):
    index([], DENSE + [KEYWORD])
    assert search("ZX81") == [KEYWORD.page_content]


def test_no_database_returns_nothing(monkeypatch):
    monkeypatch.setattr(pipeline, "_db", None)
    assert pipeline.hybrid_search("anything") == []
