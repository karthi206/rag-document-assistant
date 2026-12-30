"""
evaluate.py — Ragas evaluation on real RAG pipeline outputs.

Default usage (from backend/, using the eval venv with ragas installed):
    .\\venv-eval\\Scripts\\python.exe evaluate.py --input eval\\ragas_rows_dev.json

Collect real pipeline rows first (from backend/, using the app venv):
    .\\.venv\\Scripts\\python.exe eval\\benchmark.py --split dev --export-ragas eval\\ragas_rows_dev.json

Static judge check (hand-written examples, NOT a score for this app):
    .\\venv-eval\\Scripts\\python.exe evaluate.py --static-judge-check

Progress is saved after every scored row so a run that hits Groq's free rate
limit can be resumed by running the same command again.
"""

import argparse
import hashlib
import json
import math
import os
import sys

REFUSAL_MARKER = "cannot find"
DEFAULT_INPUT = os.path.join("eval", "ragas_rows_dev.json")
DEFAULT_PROGRESS = os.path.join("eval", "ragas_progress_dev.json")
PASS_THRESHOLD = 0.7

# ─────────────────────────────────────────
# Static judge smoke check ONLY.
# Hand-written examples about AI/ML — NEVER used as the default dataset and
# NEVER a measurement of this RAG app.
# ─────────────────────────────────────────
STATIC_JUDGE_EXAMPLES = [
    {
        "question": "What is artificial intelligence?",
        "answer": "Artificial intelligence (AI) is the simulation of human intelligence in machines that are programmed to think and learn.",
        "contexts": [
            "Artificial intelligence (AI) is the simulation of human intelligence "
            "processes by machines, especially computer systems. AI attempts to "
            "build intelligent entities that can perceive, reason, learn, and act. "
            "These systems are programmed to think and learn like humans and "
            "mimic their actions."
        ],
        "reference": "Artificial intelligence is the field of creating intelligent systems that can perform tasks requiring human-like intelligence.",
        "type": "static_smoke",
    },
    {
        "question": "What is machine learning?",
        "answer": "Machine learning is a subset of AI that enables systems to automatically learn and improve from experience without being explicitly programmed.",
        "contexts": [
            "Machine learning is a subset of artificial intelligence that enables "
            "systems to automatically learn and improve from experience without "
            "being explicitly programmed. Machine learning involves algorithms "
            "that learn from training data and improve predictions over time."
        ],
        "reference": "Machine learning is a branch of artificial intelligence where systems learn from data to improve their performance.",
        "type": "static_smoke",
    },
    {
        "question": "What is the difference between supervised and unsupervised learning?",
        "answer": "Supervised learning uses labelled training data to learn a mapping from inputs to outputs. Unsupervised learning finds hidden patterns in data without labelled examples.",
        "contexts": [
            "Supervised learning uses labelled training data to learn a mapping "
            "from inputs to outputs, training on data where the correct answer "
            "is already known. Unsupervised learning finds hidden patterns in "
            "data without labelled examples, discovering structure in unlabelled "
            "data on its own."
        ],
        "reference": "Supervised learning requires labelled data; unsupervised learning works without labels to find patterns.",
        "type": "static_smoke",
    },
    {
        "question": "What is data science?",
        "answer": "Data science is an interdisciplinary field that uses scientific methods, algorithms, and systems to extract knowledge and insights from structured and unstructured data.",
        "contexts": [
            "Data science is an interdisciplinary field that uses scientific "
            "methods, algorithms, and systems to extract knowledge and insights "
            "from structured and unstructured data. It combines statistics, "
            "programming, and domain knowledge to analyse and interpret complex "
            "data."
        ],
        "reference": "Data science is the study of extracting actionable insights from data using statistics, programming, and domain expertise.",
        "type": "static_smoke",
    },
    {
        "question": "What is a neural network?",
        "answer": "A neural network is a computational model inspired by the structure of the human brain, consisting of layers of interconnected nodes (neurons) that process data.",
        "contexts": [
            "A neural network is a computational model inspired by the structure "
            "of the human brain. Neural networks consist of an input layer, "
            "hidden layers, and an output layer, each containing interconnected "
            "nodes (neurons) with weighted connections that process data."
        ],
        "reference": "A neural network is a series of algorithms that recognise underlying relationships in data through a process that mimics the human brain.",
        "type": "static_smoke",
    },
    {
        "question": "What is deep learning?",
        "answer": "Deep learning is a subset of machine learning that uses multi-layered neural networks to model complex patterns in large datasets.",
        "contexts": [
            "Deep learning is a subset of machine learning that uses "
            "multi-layered neural networks to model complex patterns in large "
            "datasets. Deep learning models use many hidden layers to extract "
            "hierarchical features from raw data."
        ],
        "reference": "Deep learning is a type of machine learning that uses neural networks with many layers to learn from vast amounts of data.",
        "type": "static_smoke",
    },
]


def is_refusal(answer: str) -> bool:
    return REFUSAL_MARKER in (answer or "").lower()


def row_key(row: dict) -> str:
    """Stable identifier for saving and resuming per-row Ragas scores."""
    if row.get("id"):
        return str(row["id"])
    payload = json.dumps(
        {
            "question": row.get("question", ""),
            "answer": row.get("answer", ""),
            "contexts": row.get("contexts", []),
            "reference": row.get("reference", row.get("ground_truth", "")),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def partition_rows(rows: list[dict]) -> dict:
    """Separate answered rows from refusals so averages are not distorted."""
    answered, refusals = [], []
    correct_refusals, false_refusals, missed_refusals = [], [], []
    scoreable = []

    for row in rows:
        refused = bool(row["refused"]) if "refused" in row else is_refusal(row.get("answer", ""))
        is_no_answer = row.get("type") == "no_answer"
        has_reference = bool((row.get("reference") or row.get("ground_truth") or "").strip())

        if refused:
            refusals.append(row)
            if is_no_answer:
                correct_refusals.append(row)
            else:
                false_refusals.append(row)
        else:
            answered.append(row)
            if is_no_answer:
                missed_refusals.append(row)
            elif has_reference:
                scoreable.append(row)

    return {
        "answered": answered,
        "refusals": refusals,
        "correct_refusals": correct_refusals,
        "false_refusals": false_refusals,
        "missed_refusals": missed_refusals,
        "scoreable": scoreable,
    }


def to_ragas_records(rows: list[dict]) -> list[dict]:
    """Convert internal pipeline rows into the dict schema expected by Ragas."""
    return [
        {
            "question": row["question"],
            "answer": row["answer"],
            "contexts": list(row.get("contexts", [])),
            "ground_truth": row.get("reference") or row.get("ground_truth") or "",
        }
        for row in rows
    ]


def load_progress(path: str) -> dict:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_progress(path: str, progress: dict) -> None:
    if not path:
        return
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _is_valid_score(value) -> bool:
    return isinstance(value, (int, float)) and not math.isnan(value)


def summarize_results(rows: list[dict], scores_by_key: dict) -> dict:
    parts = partition_rows(rows)
    faith_vals, cp_vals = [], []
    for row in parts["scoreable"]:
        entry = scores_by_key.get(row_key(row))
        if not entry:
            continue
        if _is_valid_score(entry.get("faithfulness")):
            faith_vals.append(float(entry["faithfulness"]))
        if _is_valid_score(entry.get("context_precision")):
            cp_vals.append(float(entry["context_precision"]))

    return {
        "total_rows": len(rows),
        "scoreable": len(parts["scoreable"]),
        "scored": max(len(faith_vals), len(cp_vals)),
        "faithfulness": (sum(faith_vals) / len(faith_vals)) if faith_vals else None,
        "context_precision": (sum(cp_vals) / len(cp_vals)) if cp_vals else None,
        "answered_total": len(parts["answered"]),
        "refusals_total": len(parts["refusals"]),
        "correct_refusals": len(parts["correct_refusals"]),
        "false_refusals": len(parts["false_refusals"]),
        "missed_refusals": len(parts["missed_refusals"]),
    }


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(tok in msg for tok in ("429", "rate limit", "rate_limit", "ratelimit", "too many requests"))


def _print_summary(summary: dict, label: str, judge_model: str, app_model: str) -> None:
    print("\n" + "=" * 60)
    print(f"  RAGAS RESULTS — {label}")
    print("=" * 60)
    print(f"  App model   : {app_model}")
    print(f"  Judge model : {judge_model}")
    print(f"  Rows        : {summary['total_rows']} total, {summary['scored']}/{summary['scoreable']} scored")
    print("-" * 60)
    for metric in ("faithfulness", "context_precision"):
        val = summary[metric]
        if val is None:
            print(f"  {metric:<20}: not scored")
        else:
            status = "PASS" if val >= PASS_THRESHOLD else "BELOW THRESHOLD"
            print(f"  {metric:<20}: {val:.4f}  ({status}, threshold {PASS_THRESHOLD})")
    print("-" * 60)
    print(f"  Refusals (reported separately, excluded from Ragas averages):")
    print(f"    total refusals    : {summary['refusals_total']}")
    print(f"    correct refusals  : {summary['correct_refusals']} (no_answer refused)")
    print(f"    false refusals    : {summary['false_refusals']} (answerable refused)")
    print(f"    missed refusals   : {summary['missed_refusals']} (no_answer answered)")
    print("=" * 60)


def _score_rows(rows: list[dict], progress_path: str, judge_model: str, embed_model: str, groq_api_key: str) -> tuple[dict, bool]:
    """Score scoreable rows one at a time, flushing progress after each row."""
    try:
        from datasets import Dataset
        from langchain_groq import ChatGroq
        from langchain_huggingface import HuggingFaceEmbeddings
        from ragas import evaluate
        from ragas.run_config import RunConfig
        try:
            from ragas.metrics.collections import faithfulness, context_precision
        except ImportError:
            from ragas.metrics import faithfulness, context_precision
        try:
            from ragas.llms import LangchainLLMWrapper
            from ragas.embeddings import LangchainEmbeddingsWrapper
            use_wrappers = True
        except ImportError:
            use_wrappers = False
    except ImportError as exc:
        sys.exit(
            f"[ERROR] Could not import ragas dependencies: {exc}\n"
            "Run this script using backend\\venv-eval\\Scripts\\python.exe."
        )

    if not groq_api_key:
        sys.exit("[ERROR] GROQ_API_KEY is not set. Add it to backend/.env.")

    parts = partition_rows(rows)
    progress = load_progress(progress_path)

    pending = [
        r for r in parts["scoreable"]
        if not (
            row_key(r) in progress
            and _is_valid_score(progress[row_key(r)].get("faithfulness"))
            and _is_valid_score(progress[row_key(r)].get("context_precision"))
        )
    ]
    print(f"[INFO] Loaded {len(rows)} rows ({len(parts['scoreable'])} scoreable, "
          f"{len(parts['refusals'])} refusals, {len(pending)} remaining to score).")
    if not pending:
        return progress, False

    print(f"[INFO] Loading judge LLM: {judge_model} (Groq)")
    llm_raw = ChatGroq(model=judge_model, api_key=groq_api_key, temperature=0)
    print(f"[INFO] Loading embedding model: {embed_model}")
    embed_raw = HuggingFaceEmbeddings(model_name=embed_model)

    llm_eval = LangchainLLMWrapper(llm_raw) if use_wrappers else llm_raw
    embed_eval = LangchainEmbeddingsWrapper(embed_raw) if use_wrappers else embed_raw
    run_config = RunConfig(timeout=180, max_retries=4, max_wait=30, max_workers=1)

    rate_limited = False
    for idx, row in enumerate(pending, start=1):
        key = row_key(row)
        print(f"  [{idx}/{len(pending)}] Scoring: {row['question'][:70]}", flush=True)
        try:
            ds = Dataset.from_dict({k: [v] for k, v in to_ragas_records([row])[0].items()})
            res = evaluate(
                ds,
                metrics=[faithfulness, context_precision],
                llm=llm_eval,
                embeddings=embed_eval,
                run_config=run_config,
                raise_exceptions=True,
            )
            df = res.to_pandas()
            progress[key] = {
                "question": row["question"],
                "type": row.get("type", ""),
                "faithfulness": float(df["faithfulness"].iloc[0]),
                "context_precision": float(df["context_precision"].iloc[0]),
            }
            save_progress(progress_path, progress)
        except Exception as exc:
            save_progress(progress_path, progress)
            if _is_rate_limit_error(exc):
                print(f"[WARN] Rate limit hit after saving {len(progress)} row(s) to {progress_path}: {exc}")
                print("[INFO] Re-run the same command later to resume.")
                rate_limited = True
                break
            raise

    return progress, rate_limited


def main() -> int:
    from dotenv import load_dotenv
    load_dotenv()

    parser = argparse.ArgumentParser(description="Evaluate real RAG pipeline outputs with Ragas.")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="JSON file of real pipeline rows.")
    parser.add_argument("--progress", default=DEFAULT_PROGRESS, help="Progress JSON for save/resume.")
    parser.add_argument("--static-judge-check", action="store_true",
                        help="Run Ragas on hand-written example answers (checks the judge only, not the app).")
    parser.add_argument("--limit", type=int, default=0, help="Score at most N scoreable rows (0 = all).")
    parser.add_argument("--summary-only", action="store_true",
                        help="Print summary from saved progress without calling Groq.")
    args = parser.parse_args()

    judge_model = os.getenv("EVAL_MODEL_NAME", "openai/gpt-oss-120b")
    embed_model = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
    groq_api_key = os.getenv("GROQ_API_KEY", "")

    if args.static_judge_check:
        print("\n" + "!" * 60)
        print("  STATIC JUDGE CHECK ONLY — hand-written examples,")
        print("  NOT a score for this app.")
        print("!" * 60 + "\n")
        rows = list(STATIC_JUDGE_EXAMPLES)
        progress_path = ""
        label = "STATIC JUDGE CHECK (hand-written examples)"
        app_model = "N/A (hand-written)"
    else:
        if not os.path.exists(args.input):
            print(f"[ERROR] Input rows file not found: {args.input}")
            print("Collect real dev pipeline rows first:")
            print("  .\\.venv\\Scripts\\python.exe eval\\benchmark.py --split dev --export-ragas eval\\ragas_rows_dev.json")
            return 1
        with open(args.input, "r", encoding="utf-8") as f:
            rows = json.load(f)
        if args.limit > 0:
            limited, seen = [], 0
            for r in rows:
                is_scoreable = (not is_refusal(r.get("answer", ""))) and r.get("type") != "no_answer"
                if is_scoreable and seen >= args.limit:
                    continue
                if is_scoreable:
                    seen += 1
                limited.append(r)
            rows = limited
        progress_path = args.progress
        label = f"REAL PIPELINE ({args.input})"
        app_model = rows[0].get("model", "unknown") if rows else "unknown"

    if args.summary_only:
        progress = load_progress(progress_path)
        rate_limited = False
    else:
        progress, rate_limited = _score_rows(rows, progress_path, judge_model, embed_model, groq_api_key)

    summary = summarize_results(rows, progress)
    _print_summary(summary, label, judge_model, app_model)

    if rate_limited:
        return 2
    failed = any(
        summary[m] is not None and summary[m] < PASS_THRESHOLD
        for m in ("faithfulness", "context_precision")
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
