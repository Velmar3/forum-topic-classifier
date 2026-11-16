"""Этап 3: обучение baseline-моделей и основной модели, сохранение артефактов.

Гиперпараметры основной модели выбраны по результатам scripts/experiments.py.
Запуск: python scripts/train.py
Результат: models/model.joblib, models/baseline.joblib, models/model_meta.json,
reports/val_metrics.json
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import sklearn  # noqa: E402

from forum_topics import __version__, config, metrics  # noqa: E402
from forum_topics import models as M  # noqa: E402
from forum_topics.data import load_splits  # noqa: E402


def fit_eval(name, pipe, train, val):
    t0 = time.perf_counter()
    pipe.fit(train.text_clean, train.label)
    fit_time = round(time.perf_counter() - t0, 2)
    pred = pipe.predict(val.text_clean)
    proba = pipe.predict_proba(val.text_clean) if hasattr(pipe, "predict_proba") else None
    m = metrics.compute(val.label, pred, proba, list(pipe.classes_))
    m["fit_time_s"] = fit_time
    print(f"{name}: {m}", flush=True)
    return m


def main() -> None:
    config.MODELS_DIR.mkdir(exist_ok=True)
    train, val, _ = load_splits()
    results = {}

    majority = M.baseline_majority()
    results["baseline_majority"] = fit_eval("baseline_majority", majority, train, val)

    nb = M.baseline_nb()
    results["baseline_tfidf_nb"] = fit_eval("baseline_tfidf_nb", nb, train, val)
    joblib.dump(nb, config.BASELINE_PATH)

    main_model = M.calibrated_svc()
    results["main_tfidf_svc_calibrated"] = fit_eval("main_tfidf_svc_calibrated", main_model, train, val)
    joblib.dump(main_model, config.MODEL_PATH, compress=3)

    (config.REPORTS_DIR / "val_metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2))

    meta = {
        "model_version": __version__,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "model": "TF-IDF (слова 1-2 + символы 2-5) + LinearSVC(C=0.25, balanced) + sigmoid-калибровка",
        "classes": list(main_model.classes_),
        "train_size": len(train),
        "data_sha256": hashlib.sha256(config.RAW_PATH.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(config.MODEL_PATH.read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "val_f1_macro": results["main_tfidf_svc_calibrated"]["f1_macro"],
    }
    (config.MODELS_DIR / "model_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
