"""Unit tests for dev-only MIN_RERANK_SCORE threshold sweep and ambiguous benchmark cases.

Run from backend/:  python -m pytest tests/test_threshold_tuning.py -v
"""
import eval.benchmark as bench
import eval.tune_threshold as tt


def test_benchmark_includes_ambiguous_dev_questions():
    ambiguous = [q for q in bench.QUESTIONS if q["type"] == "ambiguous" and q["split"] == "dev"]
    assert len(ambiguous) >= 3
    for item in ambiguous:
        assert len(item["gold"]) >= 2, "Ambiguous questions should point to multiple candidate chunks"


def test_evaluate_threshold_counts_false_refusals_and_wrong_answers():
    rows = [
        {"type": "factual", "best_rerank_score": 5.0, "llm_refused": False, "llm_correct": True},
        {"type": "paraphrase", "best_rerank_score": 2.0, "llm_refused": False, "llm_correct": True},
        {"type": "follow_up", "best_rerank_score": -5.0, "llm_refused": False, "llm_correct": True},
        {"type": "no_answer", "best_rerank_score": 3.0, "llm_refused": True, "llm_correct": True},
        {"type": "no_answer", "best_rerank_score": -10.0, "llm_refused": False, "llm_correct": False},
    ]
    before = tt.score_threshold(rows, threshold=0.0)
    assert before["false_refusals"] == 1
    assert before["wrong_answers"] == 0  # -10.0 was blocked by threshold 0.0

    # Raising to 2.5 causes an extra false refusal (paraphrase at 2.0).
    higher = tt.score_threshold(rows, threshold=2.5)
    assert higher["false_refusals"] == 2
    assert higher["wrong_answers"] == 0

    # Lowering to -6.0 removes the follow-up false refusal, but lets the -10.0 no_answer stay blocked.
    lower = tt.score_threshold(rows, threshold=-6.0)
    assert lower["false_refusals"] == 0
    assert lower["wrong_answers"] == 0


def test_sweep_never_uses_test_split():
    rows = [
        {"split": "dev", "type": "factual", "best_rerank_score": 2.0, "llm_refused": False, "llm_correct": True},
        {"split": "test", "type": "factual", "best_rerank_score": -9.0, "llm_refused": False, "llm_correct": True},
    ]
    dev_only = tt.filter_dev_only(rows)
    assert len(dev_only) == 1
    assert dev_only[0]["split"] == "dev"
