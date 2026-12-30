"""Unit tests for performance metric helpers (TTFT, p50/p95, rate-limit separation, RAM).

No Groq calls or models required.
Run from backend/:  python -m pytest tests/test_perf.py -v
"""
import eval.perf as perf


def test_percentiles_p50_and_p95():
    vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    assert perf.percentile(vals, 50) == 5.5
    assert 9.5 <= perf.percentile(vals, 95) <= 10.0
    assert perf.percentile([], 50) is None


def test_separates_rate_limit_wait_from_normal_time():
    rows = [
        {"total_s": 1.0, "ttft_s": 0.4, "retrieval_s": 0.2, "rate_limit_wait_s": 0.0, "rate_limited": False},
        {"total_s": 1.2, "ttft_s": 0.5, "retrieval_s": 0.2, "rate_limit_wait_s": 0.0, "rate_limited": False},
        {"total_s": 7.5, "ttft_s": 6.8, "retrieval_s": 0.2, "rate_limit_wait_s": 6.2, "rate_limited": True},
    ]
    summary = perf.summarize_timings(rows)
    assert summary["normal"]["count"] == 2
    assert summary["normal"]["total_p50_s"] == 1.1
    assert summary["rate_limited"]["count"] == 1
    assert summary["rate_limited"]["wait_total_s"] == 6.2
    assert summary["all"]["count"] == 3
    assert summary["all"]["total_p95_s"] > summary["normal"]["total_p95_s"]


def test_get_ram_mb_returns_positive_numbers():
    ram = perf.get_ram_mb()
    assert ram["rss_mb"] > 0
    assert ram["peak_mb"] >= ram["rss_mb"]
