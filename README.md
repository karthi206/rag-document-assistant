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

`eval/benchmark.py` builds small invented PDFs, runs them through the real pipeline and compares retrieval methods. It has 26 development and 14 held-out questions, including ones with no answer.

```powershell
python eval/benchmark.py               # the app's model
python eval/benchmark.py --llm ollama  # compare with a local model
```

### Results so far

Answer model: Groq `openai/gpt-oss-20b`. The local `phi3` option has not been measured.

| Questions | Correct |
|---|---|
| Development, before adding file names to chunks | 21/26 |
| Development, after | 26/26 |
| Held-out, after | 13/14 |

Retrieval on held-out questions that have an answer (top 4):

| Method | Recall | MRR |
|---|---|---|
| Vector only | 1.00 | 0.83 |
| BM25 only | 0.89 | 0.69 |
| Fused | 1.00 | 0.86 |
| Reranked | 1.00 | 0.94 |

On this set, reranking mainly improves the order of results. Fusion adds little over vector search alone. The documents are tiny and clean, so these numbers do not predict performance on real PDFs.

## Limitations

- Local, single-user use only. There is no login, so do not expose it to a network.
- PDF text only. Scanned pages are not read.
- Search uses only the latest question, so some follow-ups can miss.
- All documents are deleted together, not one at a time.
- `evaluate.py` scores hand-written example answers. It checks the Ragas judge, not this app.

## Optional online tools

Not needed to run the app. They send data to outside services, so do not use them with private documents.

- `evaluate.py`: Ragas with a Groq judge, run by hand from the GitHub Actions tab
- `check_regression.py`, `check_projects.py`, `metrics_report.py`: LangSmith tracing tools, which need `OFFLINE=false` and tracing enabled
