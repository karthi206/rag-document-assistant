"""
perf.py — Measure RAG latency (TTFT, p50, p95), retrieval time, and RAM.

Uses only Python stdlib for RAM measurement (psapi.GetProcessMemoryInfo on Windows,
resource.getrusage elsewhere) — no extra dependencies required.

Usage (from backend/):
    .\\.venv\\Scripts\\python.exe eval\\perf.py --local-only
    .\\.venv\\Scripts\\python.exe eval\\perf.py --live --limit 5
    .\\.venv\\Scripts\\python.exe eval\\perf.py --analyze-benchmark eval\\benchmark_dev_openai-gpt-oss-20b.json
"""
import argparse
import asyncio
import ctypes
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.dirname(HERE)
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)


def percentile(values, p):
    """Linear-interpolated percentile (matches numpy default)."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (p / 100.0) * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return round(float(s[lo] + (s[hi] - s[lo]) * frac), 4)


def _bucket_stats(rows):
    totals = [r["total_s"] for r in rows if r.get("total_s") is not None]
    ttfts = [r["ttft_s"] for r in rows if r.get("ttft_s") is not None]
    retrievals = [r["retrieval_s"] for r in rows if r.get("retrieval_s") is not None]
    waits = [r.get("rate_limit_wait_s", 0.0) for r in rows]
    return {
        "count": len(rows),
        "total_p50_s": percentile(totals, 50),
        "total_p95_s": percentile(totals, 95),
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "retrieval_p50_s": percentile(retrievals, 50),
        "retrieval_p95_s": percentile(retrievals, 95),
        "wait_total_s": round(sum(waits), 4),
    }


def summarize_timings(rows):
    """Report all queries alongside normal vs rate-limit-affected buckets."""
    normal = [r for r in rows if not r.get("rate_limited")]
    limited = [r for r in rows if r.get("rate_limited")]
    return {
        "all": _bucket_stats(rows),
        "normal": _bucket_stats(normal),
        "rate_limited": _bucket_stats(limited),
    }


def get_ram_mb():
    """Return current RSS and peak RSS in MB for this process."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        handle = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
        if not ok:
            return {"rss_mb": 0.0, "peak_mb": 0.0}
        return {
            "rss_mb": round(pmc.WorkingSetSize / (1024 * 1024), 1),
            "peak_mb": round(pmc.PeakWorkingSetSize / (1024 * 1024), 1),
        }

    import resource
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # Linux reports KB; macOS reports bytes.
    denom = (1024 * 1024) if sys.platform == "darwin" else 1024.0
    rss = round(usage.ru_maxrss / denom, 1)
    return {"rss_mb": rss, "peak_mb": rss}


def hardware_info():
    """Collect OS, CPU, and RAM info without extra packages."""
    info = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor(),
        "logical_cores": os.cpu_count(),
        "total_ram_gb": None,
    }
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command",
                 "$os=Get-CimInstance Win32_OperatingSystem;"
                 "$cpu=Get-CimInstance Win32_Processor;"
                 "@{cpu=$cpu.Name;cores=$cpu.NumberOfCores;ram_gb=[math]::Round($os.TotalVisibleMemorySize/1MB,2)}|ConvertTo-Json"],
                text=True, timeout=10,
            )
            parsed = json.loads(out)
            info["cpu"] = parsed.get("cpu", info["cpu"])
            info["physical_cores"] = parsed.get("cores")
            info["total_ram_gb"] = parsed.get("ram_gb")
        except Exception:
            pass
    return info


class _RetryWaitTracker(logging.Handler):
    """Captures Groq/httpx retry wait times reported in SDK logs."""
    RETRY_RE = re.compile(r"Retrying request.*?in\s+([0-9.]+)\s+seconds", re.IGNORECASE)

    def __init__(self):
        super().__init__()
        self.reset()

    def reset(self):
        self.wait_s = 0.0
        self.hit_rate_limit = False

    def emit(self, record):
        msg = record.getMessage()
        low = msg.lower()
        if "429" in low or "rate limit" in low or "rate_limit" in low:
            self.hit_rate_limit = True
        match = self.RETRY_RE.search(msg)
        if match:
            self.wait_s += float(match.group(1))
            self.hit_rate_limit = True


def _print_summary(report):
    print("\n" + "=" * 64)
    print(f"  PERFORMANCE REPORT — {report['mode']}")
    print("=" * 64)
    print(f"  Models    : llm={report['models'].get('llm')}, "
          f"embed={report['models'].get('embed')}, rerank={report['models'].get('rerank')}")
    hw = report.get("hardware", {})
    print(f"  Hardware  : {hw.get('cpu')} | {hw.get('total_ram_gb')} GB RAM | {hw.get('os')}")
    ds = report.get("document_set", {})
    print(f"  Documents : {ds.get('files')} files, {ds.get('pages')} pages, {ds.get('chunks')} chunks")
    if report.get("ram_mb"):
        print(f"  RAM (MB)  : {report['ram_mb']}")
    if report.get("load_s"):
        print(f"  Load (s)  : {report['load_s']}")
    print("-" * 64)
    for bucket_name in ("all", "normal", "rate_limited"):
        b = report["summary"][bucket_name]
        if bucket_name == "rate_limited" and b["count"] == 0:
            print(f"  {bucket_name:<14}: 0 queries")
            continue
        print(
            f"  {bucket_name:<14}: n={b['count']} | "
            f"ret p50/p95={b['retrieval_p50_s']}/{b['retrieval_p95_s']}s | "
            f"ttft p50/p95={b['ttft_p50_s']}/{b['ttft_p95_s']}s | "
            f"total p50/p95={b['total_p50_s']}/{b['total_p95_s']}s | "
            f"wait={b['wait_total_s']}s"
        )
    print("=" * 64)


def run_benchmark(mode, limit=0, out_path="", llm_provider=""):
    work = tempfile.mkdtemp(prefix="rag_perf_")
    os.environ["VECTORSTORE_DIR"] = os.path.join(work, "vectorstore")
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"

    try:
        import app.pipeline as pipeline
        import eval.benchmark as bench
        from app.config import EMBED_MODEL, RERANK_MODEL

        if llm_provider:
            pipeline.LLM_PROVIDER = llm_provider

        ram_snapshots = {"start": get_ram_mb()}
        load_times = {}

        t0 = time.perf_counter()
        pipeline.get_embeddings()
        load_times["embed_load_s"] = round(time.perf_counter() - t0, 3)
        ram_snapshots["after_embed"] = get_ram_mb()

        t0 = time.perf_counter()
        pipeline.get_reranker()
        load_times["rerank_load_s"] = round(time.perf_counter() - t0, 3)
        ram_snapshots["after_rerank"] = get_ram_mb()

        bench.WORK = work
        t0 = time.perf_counter()
        pipeline.ingest_documents(bench.make_pdfs())
        load_times["ingest_s"] = round(time.perf_counter() - t0, 3)
        ram_snapshots["after_ingest"] = get_ram_mb()

        chosen = [i for i in bench.QUESTIONS if i["split"] == "dev"]
        if limit > 0:
            chosen = chosen[:limit]

        tracker = _RetryWaitTracker()
        logging.getLogger("groq").addHandler(tracker)
        logging.getLogger("groq._base_client").addHandler(tracker)
        logging.getLogger("groq._base_client").setLevel(logging.INFO)

        rows = []
        loop = asyncio.new_event_loop()

        for item in chosen:
            tracker.reset()
            t_ret = time.perf_counter()
            raw_docs, _ = pipeline._retrieve(item["question"])
            retrieval_s = round(time.perf_counter() - t_ret, 4)

            if mode == "local_only":
                rows.append({
                    "question": item["question"],
                    "retrieval_s": retrieval_s,
                    "ttft_s": None,
                    "total_s": retrieval_s,
                    "rate_limit_wait_s": 0.0,
                    "rate_limited": False,
                })
                continue

            # Live end-to-end streaming measurement (TTFT + total time).
            async def run_one():
                t_start = time.perf_counter()
                ttft = None
                parts = []
                async for chunk in pipeline.stream_answer(item["question"], item["history"]):
                    if chunk and ttft is None and not chunk.startswith("|||SOURCES|||"):
                        ttft = round(time.perf_counter() - t_start, 4)
                    parts.append(chunk)
                total = round(time.perf_counter() - t_start, 4)
                return "".join(parts), ttft, total

            answer, ttft_s, total_s = loop.run_until_complete(run_one())
            if answer.startswith(pipeline.MODEL_ERROR):
                print(f"[WARN] Stopped on model error: {answer}", file=sys.stderr)
                break
            rows.append({
                "question": item["question"],
                "type": item["type"],
                "retrieval_s": retrieval_s,
                "ttft_s": ttft_s,
                "total_s": total_s,
                "rate_limit_wait_s": round(tracker.wait_s, 4),
                "rate_limited": tracker.hit_rate_limit,
                "refused": "cannot find" in answer.lower(),
            })

        loop.close()
        ram_snapshots["after_queries"] = get_ram_mb()

        doc_pages = sum(len(p) for p in bench.DOCS.values())
        report = {
            "mode": mode,
            "models": {
                "llm": pipeline.active_model() if mode == "live" else "none (local-only)",
                "embed": EMBED_MODEL,
                "rerank": RERANK_MODEL,
            },
            "hardware": hardware_info(),
            "document_set": {
                "files": len(bench.DOCS),
                "pages": doc_pages,
                "chunks": len(pipeline._splits),
                "names": list(bench.DOCS.keys()),
            },
            "load_s": load_times,
            "ram_mb": ram_snapshots,
            "summary": summarize_timings(rows),
            "rows": rows,
        }
        _print_summary(report)
        if out_path:
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            print(f"Saved: {out_path}")
        return report
    finally:
        shutil.rmtree(work, ignore_errors=True)


def analyze_benchmark_file(path, slow_threshold_s=5.0):
    """Analyze saved benchmark JSON wall times (no API calls, no TTFT)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rows = []
    for r in data:
        sec = r.get("seconds")
        if sec is None:
            continue
        rows.append({
            "question": r["question"],
            "retrieval_s": None,
            "ttft_s": None,
            "total_s": float(sec),
            "rate_limit_wait_s": 0.0,
            "rate_limited": float(sec) >= slow_threshold_s,
        })
    doc_pages = 29
    doc_files = 6
    try:
        import eval.benchmark as bench
        doc_files = len(bench.DOCS)
        doc_pages = sum(len(p) for p in bench.DOCS.values())
    except Exception:
        pass
    report = {
        "mode": f"historical_benchmark ({os.path.basename(path)}; >={slow_threshold_s}s flagged as likely throttled, no TTFT)",
        "models": {"llm": data[0].get("model") if data else "unknown", "embed": "all-MiniLM-L6-v2", "rerank": "ms-marco-MiniLM-L-6-v2"},
        "hardware": hardware_info(),
        "document_set": {"files": doc_files, "pages": doc_pages, "chunks": doc_pages},
        "summary": summarize_timings(rows),
        "rows": rows,
    }
    _print_summary(report)
    return report


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--local-only", action="store_true", help="Measure local retrieval, rerank, and RAM (0 Groq calls).")
    group.add_argument("--live", action="store_true", help="Measure live streaming TTFT, p50/p95, rate-limit wait, and RAM.")
    group.add_argument("--analyze-benchmark", help="Summarize saved benchmark JSON timings (0 API calls).")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of dev questions (0 = all).")
    parser.add_argument("--llm", default="", help="Override LLM_PROVIDER (groq or ollama).")
    parser.add_argument("--out", default="", help="Save JSON report to this path.")
    args = parser.parse_args()

    if args.analyze_benchmark:
        analyze_benchmark_file(args.analyze_benchmark)
    elif args.local_only:
        run_benchmark("local_only", limit=args.limit, out_path=args.out)
    else:
        run_benchmark("live", limit=args.limit, out_path=args.out, llm_provider=args.llm)


if __name__ == "__main__":
    main()
