"""Unit tests for real-pipeline Ragas row preparation, refusal separation, and resume logic.

No Groq calls, models, or ragas package required.
Run from backend/:  python -m pytest tests/test_evaluate.py -v
"""
import json

import evaluate as eval_mod


SAMPLE_ROWS = [
    {
        "question": "How much water does the Varo K2 hold?",
        "reference": "The Varo K2 kettle holds 1.4 litres of water.",
        "contexts": ["[From: kettle k2]\nThe Varo K2 kettle holds 1.4 litres of water."],
        "answer": "1.4 litres.",
        "refused": False,
        "type": "factual",
        "split": "dev",
    },
    {
        "question": "What colour is the Varo K2?",
        "reference": "",
        "contexts": ["[From: kettle k2]\nThe Varo K2 kettle holds 1.4 litres of water."],
        "answer": "I cannot find the answer in the provided documents.",
        "refused": True,
        "type": "no_answer",
        "split": "dev",
    },
    {
        "question": "What power does the Varo K3 draw?",
        "reference": "The Varo K3 draws 2200 watts of power.",
        "contexts": ["[From: kettle k3]\nThe Varo K3 draws 2200 watts of power."],
        "answer": "I cannot find the answer in the provided documents.",
        "refused": True,
        "type": "factual",
        "split": "dev",
    },
    {
        "question": "Is there a sauna at Orbit Gym?",
        "reference": "",
        "contexts": ["[From: gym notice]\nThe Orbit Gym swimming pool is cleaned every Monday."],
        "answer": "Yes, there is a sauna.",
        "refused": False,
        "type": "no_answer",
        "split": "dev",
    },
]


def test_default_data_is_not_static_examples():
    assert not hasattr(eval_mod, "data"), "Hard-coded top-level `data` dict must be removed"
    assert hasattr(eval_mod, "STATIC_JUDGE_EXAMPLES")


def test_partition_rows_separates_refusals():
    parts = eval_mod.partition_rows(SAMPLE_ROWS)
    assert [r["question"] for r in parts["answered"]] == [
        "How much water does the Varo K2 hold?",
        "Is there a sauna at Orbit Gym?",
    ]
    assert [r["question"] for r in parts["refusals"]] == [
        "What colour is the Varo K2?",
        "What power does the Varo K3 draw?",
    ]
    assert len(parts["correct_refusals"]) == 1
    assert len(parts["false_refusals"]) == 1
    assert len(parts["missed_refusals"]) == 1


def test_ragas_scoring_excludes_no_answer_and_refusals():
    parts = eval_mod.partition_rows(SAMPLE_ROWS)
    records = eval_mod.to_ragas_records(parts["scoreable"])
    assert len(records) == 1
    assert records[0]["question"] == "How much water does the Varo K2 hold?"
    assert records[0]["ground_truth"] == "The Varo K2 kettle holds 1.4 litres of water."
    assert records[0]["contexts"] == ["[From: kettle k2]\nThe Varo K2 kettle holds 1.4 litres of water."]
    assert records[0]["answer"] == "1.4 litres."


def test_progress_save_and_resume(tmp_path):
    progress_file = tmp_path / "progress.json"
    eval_mod.save_progress(str(progress_file), {"q1": {"faithfulness": 1.0, "context_precision": 0.5}})
    loaded = eval_mod.load_progress(str(progress_file))
    assert loaded == {"q1": {"faithfulness": 1.0, "context_precision": 0.5}}
    assert json.loads(progress_file.read_text(encoding="utf-8"))["q1"]["faithfulness"] == 1.0


def test_summarize_scores_and_refusals():
    summary = eval_mod.summarize_results(
        SAMPLE_ROWS,
        {
            eval_mod.row_key(SAMPLE_ROWS[0]): {"faithfulness": 0.9, "context_precision": 1.0},
        },
    )
    assert summary["faithfulness"] == 0.9
    assert summary["context_precision"] == 1.0
    assert summary["scored"] == 1
    assert summary["refusals_total"] == 2
    assert summary["correct_refusals"] == 1
    assert summary["false_refusals"] == 1
    assert summary["missed_refusals"] == 1
