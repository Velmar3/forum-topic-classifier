"""Сравнительный анализ моделей и подбор гиперпараметров (на валидационной выборке).

Тестовая выборка здесь НЕ используется.
Запуск: python scripts/experiments.py
Результат: reports/experiments.csv (журнал всех запусков), reports/model_comparison.json
"""
from __future__ import annotations

import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forum_topics import config, metrics  # noqa: E402
from forum_topics import models as M  # noqa: E402
from forum_topics.data import load_splits  # noqa: E402

LOG_PATH = config.REPORTS_DIR / "experiments.csv"
LOG_FILE = None
FIELDS = ["run_id", "timestamp", "stage", "model", "params", "f1_macro", "accuracy",
          "f1_weighted", "precision_macro", "recall_macro", "balanced_accuracy",
          "fit_time_s", "n_features"]


def n_features(pipe) -> int:
    vec = pipe.named_steps["tfidf"]
    return int(len(vec.get_feature_names_out()))


def run(name, factory, params, stage, train, val, writer, run_id):
    pipe = factory(**params)
    t0 = time.perf_counter()
    pipe.fit(train.text_clean, train.label)
    fit_time = time.perf_counter() - t0
    pred = pipe.predict(val.text_clean)
    m = metrics.compute(val.label, pred)
    row = {"run_id": run_id, "timestamp": datetime.now().isoformat(timespec="seconds"),
           "stage": stage, "model": name, "params": json.dumps(params), **m,
           "fit_time_s": round(fit_time, 2), "n_features": n_features(pipe)}
    writer.writerow(row)
    LOG_FILE.flush()  # запись сразу на диск, чтобы журнал не терялся при прерывании
    print(f"[{stage}] {name} {params}: F1-macro={m['f1_macro']:.4f} acc={m['accuracy']:.4f} "
          f"({fit_time:.1f} c)", flush=True)
    return row


def main() -> None:
    train, val, _ = load_splits()
    rows = []
    global LOG_FILE
    with LOG_PATH.open("w", newline="", encoding="utf-8") as f:
        LOG_FILE = f
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        rid = 0
        # 1. Сравнение архитектур с параметрами по умолчанию
        for name, factory in M.CANDIDATES.items():
            rid += 1
            rows.append(run(name, factory, {}, "compare", train, val, writer, rid))
        # 2. Подбор гиперпараметров для двух лучших семейств
        grids = {
            "tfidf_svc_word_char": ("C", [0.1, 0.25, 0.5, 1.0, 2.0]),
            "tfidf_logreg_word_char": ("C", [3.0, 10.0, 30.0]),
        }
        for name, (param, values) in grids.items():
            for v in values:
                rid += 1
                rows.append(run(name, M.CANDIDATES[name], {param: v}, "tuning",
                                train, val, writer, rid))

    best = max((r for r in rows if r["stage"] == "tuning"), key=lambda r: r["f1_macro"])
    summary = {"compare": [r for r in rows if r["stage"] == "compare"],
               "best": best}
    (config.REPORTS_DIR / "model_comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))
    print("Лучшая конфигурация:", best["model"], best["params"], best["f1_macro"])


if __name__ == "__main__":
    main()
