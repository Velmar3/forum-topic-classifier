"""Оценка производительности REST API: время отклика, пропускная способность, ресурсы.

Предварительно запустите API: uvicorn api.main:app --port 8000
Запуск: python scripts/benchmark.py [--url http://localhost:8000] [--pid PID_сервера]
Результат: reports/benchmark.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from forum_topics import config  # noqa: E402

try:
    import psutil
except ImportError:  # psutil необязателен
    psutil = None


def pct(values, q):
    values = sorted(values)
    return round(values[min(len(values) - 1, int(len(values) * q))], 2)


def one(url, text):
    t0 = time.perf_counter()
    r = requests.post(f"{url}/predict", json={"text": text}, timeout=30)
    r.raise_for_status()
    return (time.perf_counter() - t0) * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--pid", type=int, default=None)
    ap.add_argument("--n", type=int, default=500)
    args = ap.parse_args()

    texts = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").text.tolist()[: args.n]
    proc = psutil.Process(args.pid) if (psutil and args.pid) else None
    for t in texts[:20]:  # прогрев
        one(args.url, t)

    result = {"n_requests": len(texts)}
    # последовательные запросы: время отклика
    lat = [one(args.url, t) for t in texts]
    result["sequential"] = {"mean_ms": round(statistics.mean(lat), 2), "p50_ms": pct(lat, 0.5),
                            "p95_ms": pct(lat, 0.95), "p99_ms": pct(lat, 0.99), "max_ms": round(max(lat), 2)}

    # параллельные запросы: пропускная способность
    for workers in (4, 16):
        if proc:
            proc.cpu_percent(None)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(workers) as ex:
            lat_c = list(ex.map(lambda t: one(args.url, t), texts))
        dur = time.perf_counter() - t0
        entry = {"rps": round(len(texts) / dur, 1), "p50_ms": pct(lat_c, 0.5), "p95_ms": pct(lat_c, 0.95)}
        if proc:
            entry["server_cpu_percent"] = proc.cpu_percent(None)
        result[f"concurrent_{workers}"] = entry

    # пакетный эндпоинт
    t0 = time.perf_counter()
    requests.post(f"{args.url}/predict/batch", json={"texts": texts[:100]}, timeout=60).raise_for_status()
    result["batch_100_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    if proc:
        mem = proc.memory_info().rss
        for ch in proc.children(recursive=True):
            mem += ch.memory_info().rss
        result["server_rss_mb"] = round(mem / 2**20, 1)
    result["model_file_mb"] = round(config.MODEL_PATH.stat().st_size / 2**20, 1)
    if psutil:
        result["host"] = {"cpu_count": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1)}

    (config.REPORTS_DIR / "benchmark.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
