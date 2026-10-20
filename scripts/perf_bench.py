"""
CPU performance benchmark of the local classification path.

    python -m scripts.perf_bench --name baseline

Measures cold import/load (this process is the cold start), warm per-stage
latency (p50/p95/p99), single-thread and concurrent throughput, peak RSS and
model size on disk. Writes outputs/experiments/<name>/perf.json.
Post texts come from the dev sets only; they are never written to the report.
"""

from __future__ import annotations

import time

_T0 = time.perf_counter()

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import statistics  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

from app.agents.ml_classifier import TFIDFClassifier  # noqa: E402
from app.agents.normalizer_agent import NormalizationAgent  # noqa: E402
from app.agents.orchestrator import MLFallbackClassifier  # noqa: E402
from app.agents.signal_engine import analyze_signals  # noqa: E402

IMPORT_S = time.perf_counter() - _T0
BENCH = Path("data/benchmarks")
REPEAT = 20
WARMUP = 20


def rss_mb() -> float | None:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / 2**20, 1)
    except ImportError:
        return None


def load_texts() -> list[str]:
    texts = []
    for name in ("system_benchmark.csv", "dev_v2.csv"):
        path = BENCH / name
        if path.exists():
            with path.open(encoding="utf-8-sig", newline="") as f:
                texts += [r["text"] for r in csv.DictReader(f)]
    return texts


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(p / 100 * len(xs)))], 3)


def time_stage(fn, texts: list[str]) -> dict:
    for t in texts[:WARMUP]:
        fn(t)
    lat = []
    for t in texts * REPEAT:
        s = time.perf_counter()
        fn(t)
        lat.append((time.perf_counter() - s) * 1000)
    return {"calls": len(lat), "p50_ms": pct(lat, 50), "p95_ms": pct(lat, 95), "p99_ms": pct(lat, 99),
            "mean_ms": round(statistics.mean(lat), 3), "max_ms": round(max(lat), 3)}


def throughput(fn, texts: list[str], workers: int) -> float:
    batch = texts * 5
    s = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fn, batch))
    return round(len(batch) / (time.perf_counter() - s), 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    t = time.perf_counter()
    engine = MLFallbackClassifier()
    tfidf = TFIDFClassifier()
    tfidf.predict("warm up")
    engine.analyze("warm up")
    load_ms = round((time.perf_counter() - t) * 1000, 1)

    texts = load_texts()
    normalizer = NormalizationAgent()
    report = {
        "cold": {"import_s": round(IMPORT_S, 3), "first_load_and_call_ms": load_ms, "rss_after_load_mb": rss_mb()},
        "unique_posts": len(texts),
        "stages": {
            "normalize": time_stage(normalizer.normalize, texts),
            "analyze_signals": time_stage(lambda x: analyze_signals(x, raw_text=x), texts),
            "tfidf_predict": time_stage(tfidf.predict, texts),
            "end_to_end": time_stage(engine.analyze, texts),
        },
        "throughput_posts_per_s": {f"{w}_threads": throughput(engine.analyze, texts, w) for w in (1, 4, 8)},
        "rss_peak_mb": rss_mb(),
        "model_disk_kb": {p.name: round(p.stat().st_size / 1024, 1) for p in Path("models").glob("*") if p.is_file()},
        "cpu_count": os.cpu_count(),
    }
    out = Path("outputs/experiments") / args.name / "perf.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for stage, m in report["stages"].items():
        print(f"{stage:<16} p50 {m['p50_ms']:>7}  p95 {m['p95_ms']:>7}  p99 {m['p99_ms']:>7}  max {m['max_ms']:>8} ms")
    print(f"cold import {report['cold']['import_s']} s, load {load_ms} ms, rss {report['rss_peak_mb']} MB")
    print(f"throughput {report['throughput_posts_per_s']}\nreport: {out}")


if __name__ == "__main__":
    main()
