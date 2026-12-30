"""Этап 4: оценка качества на отложенной тестовой выборке.

Запуск: python scripts/evaluate.py
Результат: reports/test_metrics.json, reports/classification_report.csv,
reports/errors_sample.csv, reports/robustness.json (качество по подгруппам длины – в test_metrics.json),
reports/top_features.json, графики в reports/figures/.
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import classification_report, confusion_matrix  # noqa: E402

from forum_topics import config, metrics  # noqa: E402
from forum_topics import models as M  # noqa: E402
from forum_topics.data import clean_text, load_splits  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "figure.dpi": 150})
RU = config.LABELS_RU


# ---------- зашумление для проверки устойчивости ----------
def typos(text: str, rate: float, rng: random.Random) -> str:
    chars = list(text)
    out = []
    for ch in chars:
        r = rng.random()
        if ch.isalpha() and r < rate / 3:
            continue  # пропуск символа
        if ch.isalpha() and r < 2 * rate / 3:
            out.append(rng.choice("абвгдежзиклмнопрстуфхцчшщыэюя"))  # замена
            continue
        out.append(ch)
        if ch.isalpha() and r < rate:
            out.append(ch)  # удвоение
    return "".join(out)


def truncate(text: str, share: float) -> str:
    words = text.split()
    return " ".join(words[: max(1, int(len(words) * share))])


def ece(proba: np.ndarray, y_true: np.ndarray, classes: list, bins: int = 10):
    conf = proba.max(axis=1)
    pred = np.array(classes)[proba.argmax(axis=1)]
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total, curve = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        acc, c = correct[mask].mean(), conf[mask].mean()
        total += mask.mean() * abs(acc - c)
        curve.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": int(mask.sum()),
                      "confidence": round(float(c), 3), "accuracy": round(float(acc), 3)})
    return round(float(total), 4), curve


def main() -> None:
    train, _, test = load_splits()
    model = joblib.load(config.MODEL_PATH)
    nb = joblib.load(config.BASELINE_PATH)
    majority = M.baseline_majority().fit(train.text_clean, train.label)
    classes = list(model.classes_)
    X, y = test.text_clean, test.label.values

    # 1. Метрики: основная модель vs baseline
    table = {}
    for name, mdl in (("Baseline: самый частый класс", majority),
                      ("Baseline: TF-IDF + Naive Bayes", nb),
                      ("Основная: TF-IDF (слова+символы) + LinearSVC", model)):
        pred = mdl.predict(X)
        table[name] = metrics.compute(y, pred, mdl.predict_proba(X), list(mdl.classes_))
    proba = model.predict_proba(X)
    pred = np.array(classes)[proba.argmax(axis=1)]
    main_m = table["Основная: TF-IDF (слова+символы) + LinearSVC"]
    ece_val, ece_curve = ece(proba, y, classes)
    result = {"comparison": table, "target_metric": config.TARGET_METRIC,
              "target_value": config.TARGET_VALUE,
              "target_reached": main_m[config.TARGET_METRIC] >= config.TARGET_VALUE,
              "ece": ece_val, "calibration_curve": ece_curve, "test_size": int(len(test))}
    (config.REPORTS_DIR / "test_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))

    rep = pd.DataFrame(classification_report(y, pred, output_dict=True, zero_division=0)).T
    rep.index = [RU.get(i, i) for i in rep.index]
    rep.round(3).to_csv(config.REPORTS_DIR / "classification_report.csv")

    # 2. Матрица ошибок (нормированная по строкам)
    cm = confusion_matrix(y, pred, labels=classes, normalize="true")
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    names = [RU[c] for c in classes]
    ax.set_xticks(range(len(classes)), names, rotation=60, ha="right")
    ax.set_yticks(range(len(classes)), names)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] >= 0.02:
                ax.text(j, i, f"{cm[i, j]:.2f}".replace(".", ","), ha="center", va="center", fontsize=7.5,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    ax.set_title("Нормированная матрица ошибок (тестовая выборка)")
    fig.colorbar(im, fraction=0.04)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "confusion_matrix.png")
    plt.close(fig)

    # самые частые пары путаницы
    cm_abs = confusion_matrix(y, pred, labels=classes)
    pairs = [(RU[classes[i]], RU[classes[j]], int(cm_abs[i, j]))
             for i in range(len(classes)) for j in range(len(classes)) if i != j]
    pairs.sort(key=lambda p: -p[2])
    result["top_confusions"] = pairs[:10]

    # 3. Примеры ошибок
    err = test.assign(pred=pred, confidence=proba.max(axis=1))
    err = err[err.label != err.pred]
    err = err.assign(true_ru=err.label.map(RU), pred_ru=err.pred.map(RU))
    err.sort_values("confidence", ascending=False)[
        ["text", "true_ru", "pred_ru", "confidence"]].to_csv(
        config.REPORTS_DIR / "errors_sample.csv", index=False)
    result["errors_total"] = int(len(err))
    result["errors_high_confidence"] = int((err.confidence >= 0.8).sum())

    # 4. Качество по подгруппам: длина сообщения
    words = test.text_clean.str.split().str.len()
    buckets = pd.cut(words, [0, 40, 70, 110, 180, 10_000], labels=["≤40", "41–70", "71–110", "111–180", ">180"])
    sub = {}
    for b in buckets.cat.categories:
        mask = (buckets == b).values
        sub[str(b)] = {"n": int(mask.sum()), **metrics.compute(y[mask], pred[mask])}
    result["subgroups_length"] = sub

    # 5. Устойчивость к шуму
    rng = random.Random(config.RANDOM_STATE)
    rob = {"clean": main_m["f1_macro"]}
    no_code = test.text.str.replace(r"\[code\].*?(\[/code\]|$)", " ", regex=True, flags=re.DOTALL)
    variants = {
        "typos_5%": [typos(t, 0.05, rng) for t in test.text],
        "typos_10%": [typos(t, 0.10, rng) for t in test.text],
        "typos_20%": [typos(t, 0.20, rng) for t in test.text],
        "upper_case": [t.upper() for t in test.text],
        "title_only": test.title.tolist(),
        "no_code": no_code.tolist(),
        "first_25%_words": [truncate(t, 0.25) for t in test.text],
    }
    for name, texts in variants.items():
        cleaned = [clean_text(t) for t in texts]
        rob[name] = {"main": metrics.compute(y, model.predict(cleaned))["f1_macro"],
                     "nb": metrics.compute(y, nb.predict(cleaned))["f1_macro"]}
    (config.REPORTS_DIR / "robustness.json").write_text(json.dumps(rob, ensure_ascii=False, indent=2))
    result["robustness"] = rob

    # 6. Интерпретация: наиболее значимые признаки по классам
    vec = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    coefs = np.mean([c.estimator.coef_ for c in clf.calibrated_classifiers_], axis=0)
    fnames = vec.get_feature_names_out()
    top = {}
    for k, c in enumerate(classes):
        idx = np.argsort(coefs[k])[::-1]
        words_only = [fnames[i].split("__", 1)[1] for i in idx if fnames[i].startswith("word__")][:10]
        top[RU[c]] = words_only
    (config.REPORTS_DIR / "top_features.json").write_text(json.dumps(top, ensure_ascii=False, indent=2))

    # графики: F1 по классам, сравнение с baseline, устойчивость, калибровка
    f1_cls = rep.drop(index=["accuracy", "macro avg", "weighted avg"])["f1-score"].sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    f1_cls.plot.barh(ax=ax, color="#4C72B0")
    ax.axvline(config.TARGET_VALUE, color="red", ls="--", lw=1, label=f"цель macro-F1 = {config.TARGET_VALUE}")
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1-мера")
    ax.set_title("F1-мера по классам (тестовая выборка)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "f1_by_class.png")
    plt.close(fig)

    cmp_df = pd.DataFrame(table).T[["f1_macro", "accuracy", "f1_weighted", "top3_accuracy"]]
    fig, ax = plt.subplots(figsize=(8, 4))
    cmp_df.T.plot.bar(ax=ax, rot=0, color=["#BBBBBB", "#DD8452", "#4C72B0"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Сравнение основной модели с baseline (тест)")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "baseline_comparison.png")
    plt.close(fig)

    names_r = list(variants)
    fig, ax = plt.subplots(figsize=(8, 4))
    xs = np.arange(len(names_r) + 1)
    ax.bar(xs - 0.2, [rob["clean"]] + [rob[n]["main"] for n in names_r], 0.4, label="Основная модель")
    nb_clean = table["Baseline: TF-IDF + Naive Bayes"]["f1_macro"]
    ax.bar(xs + 0.2, [nb_clean] + [rob[n]["nb"] for n in names_r], 0.4, label="Baseline NB")
    ax.set_xticks(xs, ["исходный"] + names_r, rotation=20)
    ax.set_ylabel("macro-F1")
    ax.set_title("Устойчивость к зашумлённым и неполным входам")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "robustness.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="идеальная калибровка")
    ax.plot([p["confidence"] for p in ece_curve], [p["accuracy"] for p in ece_curve], "o-",
            label=f"модель (ECE={ece_val:.3f})")
    ax.set_xlabel("Средняя уверенность")
    ax.set_ylabel("Доля верных ответов")
    ax.set_title("Калибровка вероятностей")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "calibration.png")
    plt.close(fig)

    (config.REPORTS_DIR / "test_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ("calibration_curve",)},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
