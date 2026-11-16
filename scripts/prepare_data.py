"""Этап 2: подготовка данных, паспорт датасета и разведочный анализ (EDA).

Запуск: python scripts/prepare_data.py
Результат: data/processed/{train,val,test}.csv, reports/eda.json,
reports/dataset_passport.md, графики в reports/figures/.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from forum_topics import config  # noqa: E402
from forum_topics.data import clean_text, load_raw, prepare, split  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "figure.dpi": 150})


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    flags = raw[config.TOPIC_COLUMNS] >= config.LABEL_THRESHOLD
    n_topics = flags.sum(axis=1)
    raw_clean = raw["text"].map(clean_text)

    eda: dict = {
        "raw": {
            "rows": int(len(raw)),
            "columns": int(raw.shape[1]),
            "missing_text": int(raw["text"].isna().sum()),
            "missing_scores": int(raw[config.TOPIC_COLUMNS].isna().sum().sum()),
            "exact_duplicates": int(raw["text"].duplicated().sum()),
            "duplicates_after_cleaning": int(raw_clean.duplicated().sum()),
            "topics_per_message": {int(k): int(v) for k, v in n_topics.value_counts().sort_index().items()},
            "topic_frequency_multilabel": {c: int(flags[c].sum()) for c in config.TOPIC_COLUMNS},
            "fractional_scores_share": float(
                ((raw[config.TOPIC_COLUMNS] > 0) & (raw[config.TOPIC_COLUMNS] < 1)).values.mean()),
            "sha256": sha256(config.RAW_PATH),
        }
    }

    data = prepare(raw)
    train, val, test = split(data)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part[["text", "text_clean", "label"]].to_csv(config.PROCESSED_DIR / f"{name}.csv", index=False)

    lengths_chars = data["text_clean"].str.len()
    lengths_words = data["text_clean"].str.split().str.len()
    counts = data["label"].value_counts()
    eda["processed"] = {
        "rows": int(len(data)),
        "removed_multilabel": int((n_topics > 1).sum()),
        "classes": int(data["label"].nunique()),
        "class_counts": {k: int(v) for k, v in counts.items()},
        "imbalance_ratio": round(float(counts.max() / counts.min()), 2),
        "length_chars": {k: round(float(v), 1) for k, v in lengths_chars.describe().items()},
        "length_words": {k: round(float(v), 1) for k, v in lengths_words.describe().items()},
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "split_class_counts": {
            name: {k: int(v) for k, v in part["label"].value_counts().items()}
            for name, part in (("train", train), ("val", val), ("test", test))
        },
        "overlap_train_test": int(len(set(train.text_clean) & set(test.text_clean))),
    }
    (config.REPORTS_DIR / "eda.json").write_text(json.dumps(eda, ensure_ascii=False, indent=2))

    # --- графики ---
    ru = counts.rename(index=config.LABELS_RU).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    ru.plot.barh(ax=ax, color="#4C72B0")
    ax.set_xlabel("Количество сообщений")
    ax.set_title("Распределение классов (после предобработки)")
    for i, v in enumerate(ru.values):
        ax.text(v + 20, i, str(v), va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "class_distribution.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(lengths_words, bins=50, color="#55A868")
    ax.set_xlabel("Длина сообщения, слов")
    ax.set_ylabel("Количество сообщений")
    ax.set_title("Распределение длины сообщений")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "length_hist.png")
    plt.close(fig)

    order = data.groupby("label")["text_clean"].apply(lambda s: s.str.split().str.len().median()).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.boxplot([data.loc[data.label == c, "text_clean"].str.split().str.len() for c in order.index],
               orientation="horizontal", showfliers=False)
    ax.set_yticklabels([config.LABELS_RU[c] for c in order.index])
    ax.set_xlabel("Длина сообщения, слов")
    ax.set_title("Длина сообщений по классам")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "length_by_class.png")
    plt.close(fig)

    nt = pd.Series(eda["raw"]["topics_per_message"])
    fig, ax = plt.subplots(figsize=(6, 3.5))
    nt.plot.bar(ax=ax, color="#C44E52")
    ax.set_xlabel("Число тем в сообщении (исходная разметка)")
    ax.set_ylabel("Сообщений")
    ax.set_title("Многометочность исходного датасета")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "topics_per_message.png")
    plt.close(fig)

    write_passport(eda)
    print(json.dumps(eda["processed"]["split_sizes"], ensure_ascii=False))


def write_passport(eda: dict) -> None:
    r, p = eda["raw"], eda["processed"]
    lines = [
        "# Паспорт датасета",
        "",
        "| Параметр | Значение |",
        "|---|---|",
        "| Название | Russian Sensitive Topics, версия 3 (Skoltech NLP) |",
        "| Источник | https://github.com/s-nlp/inappropriate-sensitive-topics (файл Version3/sensitive_topics.csv) |",
        "| Происхождение текстов | сообщения форума 2ch.hk и вопросы сервиса «Ответы Mail.ru» |",
        "| Разметка | краудсорсинг (Яндекс.Толока), 18 тем, оценка 0..1 |",
        "| Лицензия | CC BY-NC-SA 4.0 (некоммерческое использование) |",
        "| Язык / модальность | русский / текст |",
        f"| Объём исходный | {r['rows']} сообщений, {r['columns']} столбцов |",
        f"| SHA-256 исходного файла | `{r['sha256']}` |",
        f"| Пропуски | текст: {r['missing_text']}, оценки: {r['missing_scores']} |",
        f"| Дубликаты | точные: {r['exact_duplicates']}, после нормализации: {r['duplicates_after_cleaning']} |",
        f"| Объём после предобработки | {p['rows']} сообщений, {p['classes']} классов |",
        f"| Исключено многометочных | {p['removed_multilabel']} |",
        f"| Дисбаланс (max/min) | {p['imbalance_ratio']} |",
        f"| Средняя длина | {p['length_chars']['mean']} симв., {p['length_words']['mean']} слов |",
        f"| Разбиение | train {p['split_sizes']['train']} / val {p['split_sizes']['val']} / test {p['split_sizes']['test']} (стратифицированное, seed={config.RANDOM_STATE}) |",
        "",
        "Содержание: тексты содержат ненормативную лексику и оскорбления (особенности исходных площадок).",
    ]
    (config.REPORTS_DIR / "dataset_passport.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
