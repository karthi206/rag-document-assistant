"""Unit tests for retrieval Context Precision next to Recall@4 and MRR.

Run from backend/:  python -m pytest tests/test_retrieval_metrics.py -v
"""
from langchain_core.documents import Document

import eval.benchmark as bench


def doc(source, text):
    return Document(page_content=text, metadata={"source": source, "page": 0})


def test_context_precision_perfect_ranking():
    gold = [("a.pdf", "fact 1"), ("b.pdf", "fact 2")]
    docs = [doc("a.pdf", "fact 1"), doc("b.pdf", "fact 2"), doc("c.pdf", "noise")]
    assert bench.context_precision(docs, gold) == 1.0


def test_context_precision_penalizes_noise_before_relevant():
    gold = [("a.pdf", "fact 1")]
    docs = [doc("c.pdf", "noise"), doc("a.pdf", "fact 1"), doc("d.pdf", "noise")]
    assert bench.context_precision(docs, gold) == 0.5


def test_context_precision_multi_doc_mixed_positions():
    gold = [("a.pdf", "fact 1"), ("b.pdf", "fact 2")]
    docs = [doc("c.pdf", "noise"), doc("a.pdf", "fact 1"), doc("d.pdf", "noise"), doc("b.pdf", "fact 2")]
    # relevant at rank 2 (P@2=1/2) and rank 4 (P@4=2/4) -> average = 0.5
    assert bench.context_precision(docs, gold) == 0.5


def test_context_precision_zero_when_nothing_relevant():
    gold = [("a.pdf", "fact 1")]
    docs = [doc("c.pdf", "noise"), doc("d.pdf", "other")]
    assert bench.context_precision(docs, gold) == 0.0
