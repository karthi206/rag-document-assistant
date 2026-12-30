"""Verify check_regression.py uses 'answer rate' instead of 'citation coverage'.

Run from backend/:  python -m pytest tests/test_check_regression_naming.py -v
"""
import os


def test_check_regression_uses_answer_rate():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "check_regression.py")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    assert "citation coverage" not in text.lower()
    assert "citation_coverage" not in text.lower()
    assert "MIN_ANSWER_RATE_PCT" in text
    assert "Answer rate" in text
