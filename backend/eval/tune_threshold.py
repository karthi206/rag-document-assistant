"""
tune_threshold.py — Sweep MIN_RERANK_SCORE on development questions ONLY.

Never reads or scores the held-out (--split test) questions.
Reports threshold-gate false refusals and wrong answers before and after.

Usage (from backend/):
    .\\.venv\\Scripts\\python.exe eval\\tune_threshold.py
    .\\.venv\\Scripts\\python.exe eval\\tune_threshold.py --saved-answers eval\\benchmark_dev_openai-gpt-oss-20b.json
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.dirname(HERE)
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)


def filter_dev_only(rows):
    """Hard guard: never allow test-split rows into threshold tuning."""
    return [r for r in rows if r.get("split", "dev") == "dev"]


def score_threshold(rows, threshold):
    """
    Evaluate a refusal threshold against dev rows.

    Each row has: type, best_rerank_score, and optional llm_refused / llm_correct.
    If llm_refused/llm_correct are absent, computes gate-only counts (worst-case
    assumes any no_answer passing the gate could produce a wrong answer).
    """
    false_refusals = 0
    wrong_answers = 0
    correct_refusals = 0
    gate_passed_no_answer = 0
    gate_refused_answerable = 0

    for row in rows:
        score = row.get("best_rerank_score")
        gate_refused = (score is None) or (score < threshold)
        is_no_answer = row.get("type") == "no_answer"

        if is_no_answer:
            if gate_refused:
                correct_refusals += 1
            else:
                gate_passed_no_answer += 1
                if "llm_refused" in row:
                    if row["llm_refused"]:
                        correct_refusals += 1
                    else:
                        wrong_answers += 1
                else:
                    wrong_answers += 1
        else:
            if gate_refused:
                gate_refused_answerable += 1
                false_refusals += 1
            elif "llm_refused" in row:
                if row["llm_refused"]:
                    false_refusals += 1
                elif not row.get("llm_correct", True):
                    wrong_answers += 1

    return {
        "threshold": threshold,
        "false_refusals": false_refusals,
        "wrong_answers": wrong_answers,
        "correct_refusals": correct_refusals,
        "gate_refused_answerable": gate_refused_answerable,
        "gate_passed_no_answer": gate_passed_no_answer,
        "total_errors": false_refusals + wrong_answers,
    }


def collect_dev_scores(saved_answers_path=""):
    work = tempfile.mkdtemp(prefix="rag_thresh_")
    os.environ["VECTORSTORE_DIR"] = os.path.join(work, "vectorstore")
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"

    try:
        import app.pipeline as pipeline
        import eval.benchmark as bench

        bench.WORK = work
        summary = pipeline.ingest_documents(bench.make_pdfs())
        if summary["failed"]:
            sys.exit(f"Ingestion failed: {summary}")

        saved = {}
        if saved_answers_path and os.path.exists(saved_answers_path):
            with open(saved_answers_path, "r", encoding="utf-8") as f:
                for r in json.load(f):
                    if r.get("split", "dev") == "dev":
                        saved[r["question"]] = r

        dev_questions = filter_dev_only(bench.QUESTIONS)
        rows = []
        for item in dev_questions:
            _, ranked = pipeline._retrieve(item["question"])
            best = float(ranked[0][1]) if ranked else None
            row = {
                "split": "dev",
                "type": item["type"],
                "question": item["question"],
                "best_rerank_score": best,
            }
            if item["question"] in saved:
                prior = saved[item["question"]]
                row["llm_refused"] = "cannot find" in prior.get("answer", "").lower()
                row["llm_correct"] = bool(prior.get("correct", False))
            rows.append(row)
        return rows
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--saved-answers", default=os.path.join(HERE, "benchmark_dev_openai-gpt-oss-20b.json"))
    parser.add_argument("--current", type=float, default=0.0)
    args = parser.parse_args()

    rows = collect_dev_scores(args.saved_answers)
    print(f"Collected rerank scores for {len(rows)} DEV questions (test split excluded).\n")
    print(f"{'score':>8}  {'type':<11} {'llm':<8} question")
    print("-" * 76)
    for r in sorted(rows, key=lambda x: x["best_rerank_score"] if x["best_rerank_score"] is not None else -999):
        llm_flag = ("refused" if r["llm_refused"] else ("ok" if r["llm_correct"] else "bad")) if "llm_refused" in r else "n/a"
        print(f"{r['best_rerank_score']:8.3f}  {r['type']:<11} {llm_flag:<8} {r['question']}")

    candidates = sorted(set([-12.0, -8.0, -6.0, -5.0, -4.0, -2.0, -1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, args.current]))

    print("\n--- Threshold sweep (using saved LLM answers where present; gate-only otherwise) ---")
    print(f"{'thresh':>7} {'false_ref':>10} {'wrong_ans':>10} {'gate_ref_ans':>13} {'gate_pass_na':>13} {'errors':>7}")
    results = []
    for t in candidates:
        res = score_threshold(rows, t)
        results.append(res)
        print(f"{t:7.1f} {res['false_refusals']:10d} {res['wrong_answers']:10d} "
              f"{res['gate_refused_answerable']:13d} {res['gate_passed_no_answer']:13d} {res['total_errors']:7d}")

    # Pick lowest total_errors; break ties by fewest false refusals, then highest threshold (more conservative).
    best = min(results, key=lambda r: (r["total_errors"], r["false_refusals"], -r["threshold"]))
    before = score_threshold(rows, args.current)
    print("\n--- Before vs After (dev only) ---")
    print(f"Before (MIN_RERANK_SCORE={args.current}): false_refusals={before['false_refusals']}, "
          f"wrong_answers={before['wrong_answers']}, gate_passed_no_answer={before['gate_passed_no_answer']}")
    print(f"Best   (MIN_RERANK_SCORE={best['threshold']}): false_refusals={best['false_refusals']}, "
          f"wrong_answers={best['wrong_answers']}, gate_passed_no_answer={best['gate_passed_no_answer']}")

    out_path = os.path.join(HERE, "threshold_sweep_dev.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "sweep": results, "before": before, "best": best}, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
