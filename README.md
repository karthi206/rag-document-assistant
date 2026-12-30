# RAG Document Assistant

Ask questions about your own PDF files. Search and reranking run on your machine. Answers are written by a model on Groq's API by default, or by a local model through Ollama.

**Privacy:** with Groq, your question, recent chat and the retrieved text from your documents are sent to Groq. Use Ollama for private documents.

## How it works

1. **Ingest:** PDF text is split into 300-character chunks (50 overlap), embedded with `all-MiniLM-L6-v2` and stored in Chroma.
2. **Search:** vector search and BM25 keyword search are merged with Reciprocal Rank Fusion.
3. **Rerank:** a cross-encoder (`ms-marco-MiniLM-L-6-v2`) picks the best 4 chunks. Each carries its file name.
4. **Refuse or answer:** if the best rerank score is too low, the app says it cannot find the answer. Otherwise the answer model streams one.
5. **Cite:** the file and page of the retrieved chunks are shown under the answer. These are the sources searched, not a per-sentence proof.

The backend is FastAPI. The frontend is a single page of plain HTML, CSS and JavaScript (`frontend/index.html`), served by Vite.

## Setup

You need Python 3.11 or newer, Node.js 18 or newer and a [Groq API key](https://console.groq.com/keys). Run these once:

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python download_models.py

cd ..\frontend
npm install
```

Then put your key in `backend/.env` as `GROQ_API_KEY=`.

To answer locally instead, install [Ollama](https://ollama.com), run `ollama pull phi3` and set `LLM_PROVIDER=ollama`.

## Run

Use two terminals:

```powershell
cd backend
.venv\Scripts\activate
python run.py
```

```powershell
cd frontend
npm run dev
```

Open http://localhost:5173.

## Features

- Upload up to 5 PDFs at a time, 10 MB each
- Duplicates detected by content; a changed file with the same name replaces the old one
- Short chat history for follow-up wording
- Clear chat, or delete all stored documents
- `python ingest.py` adds everything in `backend/documents/` without the server (stop the server first)

## Tests

```powershell
cd backend
pip install -r requirements-dev.txt
python -m pytest tests --ignore=tests/test_rag.py
```

These need no models or keys and run in CI on every push. `python tests/test_rag.py` is a separate smoke script for the Ollama setup.

## Benchmark

`eval/benchmark.py` builds small invented PDFs (6 files, 29 pages, 29 chunks), runs them through the real pipeline and compares retrieval methods on Recall@4, MRR and Context Precision. It includes development questions (factual, keyword, paraphrase, filename, multi-doc, follow-up, injection, ambiguous and no-answer) plus a held-out `--split test` set.

```powershell
python eval/benchmark.py               # the app's model
python eval/benchmark.py --llm ollama  # compare with a local model
python eval/benchmark.py --retrieval-only
python eval/tune_threshold.py          # dev-only MIN_RERANK_SCORE sweep
python eval/perf.py --local-only       # retrieval latency and RAM (no API calls)
```

### Results so far

Answer model: Groq `openai/gpt-oss-20b`. The local `phi3` option has not been measured.

| Questions | Correct |
|---|---|
| Development, before adding file names to chunks | 21/26 |
| Development, after | 26/26 |
| Held-out, after | 13/14 |

Retrieval on development questions (top 4, expanded set with 29 labelled queries including 4 ambiguous and 9 follow-ups):

| Method | Recall | MRR | Context Precision |
|---|---|---|---|
| Vector only | 0.97 | 0.82 | 0.82 |
| BM25 only | 0.90 | 0.77 | 0.77 |
| Fused | 0.97 | 0.89 | 0.89 |
| Reranked | 1.00 | 0.89 | 0.89 |

On the original 19 labelled dev queries (before the extra follow-up and ambiguous questions): Vector `0.95 / 0.82 / 0.82`, BM25 `0.84 / 0.73 / 0.73`, Fused `0.95 / 0.82 / 0.83`, Reranked `1.00 / 0.91 / 0.92` (Recall / MRR / Context Precision).

Retrieval on held-out questions that have an answer (top 4, historical run):

| Method | Recall | MRR |
|---|---|---|
| Vector only | 1.00 | 0.83 |
| BM25 only | 0.89 | 0.69 |
| Fused | 1.00 | 0.86 |
| Reranked | 1.00 | 0.94 |

Follow-up retrieval (9 dev follow-ups): using only the latest query got Recall `1.00`, MRR `0.72`, Context Precision `0.72`. Naively prepending the previous user question dropped Recall to `0.89` and MRR to `0.69`, so query rewriting was not added.

Refusal threshold `MIN_RERANK_SCORE` (30 dev questions; saved `openai/gpt-oss-20b` answers on the original 26, gate-only on the 4 new ambiguous ones):

| Threshold | False refusals | Wrong answers | No-answer passed to LLM |
|---|---|---|---|
| `0.0` (before) | 2 | 0 | 4/7 |
| `-6.0` (after) | 0 | 0 | 6/7 |

### Performance

Hardware: Intel Core i5-10210U (1.60 GHz), 15.85 GB RAM, Windows 11 Home (reported by Python as `Windows-10-10.0.26300-SP0`). Document set: 6 invented PDFs, 29 pages, 29 chunks. Models: `all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2`.

- Local model load times: embedding `0.71s`, reranker `0.32s`, ingest `1.11s`
- Local retrieval + rerank (26 dev queries): p50 `0.127s`, p95 `0.153s`
- Process RAM (RSS): `463.6 MB` at import, `574.4 MB` after embedding model, `666.2 MB` after reranker, `713.7 MB` after ingest, `721.1 MB` after 26 queries
- Historical Groq total wall time (`benchmark_dev_openai-gpt-oss-20b.json`, no TTFT recorded): all 26 queries p50 `6.85s` / p95 `7.90s`; queries under 5s (n=11) p50 `1.70s` / p95 `3.45s`; queries >= 5s (n=15, likely throttled) p50 `7.00s` / p95 `7.96s`

Live streaming TTFT (`eval/perf.py --live`) and live Ragas scoring on `eval/ragas_rows_dev.json` have not yet been run (they require Groq API calls).

The invented PDFs are tiny and clean, so these numbers do not predict performance on real PDFs.

## Limitations

- Local, single-user use only (`127.0.0.1:8000`). There is no login, so do not expose it to a network.
- PDF text only. Scanned pages are not read.
- Search uses only the latest question; follow-up Recall@4 is `1.00` on the tiny dev set, but MRR drops to `0.72` on short ellipses.
- Source boxes are hidden on refusals, but shown sources are still the retrieved chunks rather than per-claim proof.
- Chat history is bounded (`MAX_HISTORY_MESSAGES=20`, `MAX_HISTORY_MSG_CHARS=4000`, `MAX_HISTORY_TOTAL_CHARS=20000`) and `/api/chat` + `/api/upload` share a simple in-memory rate limit (`RATE_LIMIT_REQUESTS=20` per `RATE_LIMIT_WINDOW_S=60`s).
- All documents are deleted together, not one at a time.
- Live Ragas scoring on real dev rows and live TTFT benchmarking have not been executed yet to conserve Groq's free quota.
- The 4 new ambiguous dev questions have not yet been run through the answer model.

## Optional online tools

Not needed to run the app. They send data to outside services, so do not use them with private documents.

- `evaluate.py`: Ragas (`faithfulness`, `context_precision`) with a Groq judge on real pipeline rows (`eval/ragas_rows_dev.json`, saved and resumable per row). Refusals are reported separately. Pass `--static-judge-check` for the hand-written judge smoke test only.
- `check_regression.py`, `check_projects.py`, `metrics_report.py`: LangSmith tracing tools, which need `OFFLINE=false` and tracing enabled. `check_regression.py` checks answer rate (`MIN_ANSWER_RATE_PCT`) and P95 latency.
