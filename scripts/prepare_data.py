"""Этап 2: подготовка данных, паспорт датасета и разведочный анализ (EDA).

Запуск: python scripts/prepare_data.py   (после scripts/build_dataset.py)
Результат: data/processed/{train,val,test}.parquet, reports/eda.json,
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
from forum_topics.data import load_raw, prepare, split  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "figure.dpi": 150})
RU = config.LABELS_RU


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    src_path = config.REPORTS_DIR / "source_stats.json"
    source = json.loads(src_path.read_text()) if src_path.exists() else None

    raw = load_raw()
    raw_has_code = raw["text"].str.contains(r"\[code\]", regex=True)
    eda: dict = {
        "source": source,
        "raw": {
            "rows": int(len(raw)),
            "columns": list(raw.columns),
            "missing": {c: int(v) for c, v in raw.isna().sum().items()},
            "empty_body": int((raw["text"].str.strip() == raw["title"].str.strip()).sum()),
            "exact_duplicates": int(raw["text"].duplicated().sum()),
            "share_with_code": round(float(raw_has_code.mean()), 3),
            "years": {int(k): int(v) for k, v in
                      pd.to_datetime(raw["timestamp"], unit="s").dt.year.value_counts().sort_index().items()},
            "sha256": sha256(config.RAW_PATH),
        },
    }

    data = prepare(raw)
    train, val, test = split(data)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part[["question_id", "title", "text", "text_clean", "tags", "label"]].to_parquet(
            config.PROCESSED_DIR / f"{name}.parquet", index=False)

    lengths_chars = data["text_clean"].str.len()
    lengths_words = data["text_clean"].str.split().str.len()
    counts = data["label"].value_counts()
    eda["processed"] = {
        "rows": int(len(data)),
        "removed_duplicates": int(len(raw) - len(data)),
        "classes": int(data["label"].nunique()),
        "class_counts": {k: int(v) for k, v in counts.items()},
        "imbalance_ratio": round(float(counts.max() / counts.min()), 2),
        "length_chars": {k: round(float(v), 1) for k, v in lengths_chars.describe().items()},
        "length_words": {k: round(float(v), 1) for k, v in lengths_words.describe().items()},
        "median_words_by_class": {k: float(v) for k, v in
                                  data.groupby("label")["text_clean"].apply(lambda s: s.str.split().str.len().median()).items()},
        "code_share_by_class": {k: round(float(v), 3) for k, v in
                                data.assign(code=data["text"].str.contains(r"\[code\]", regex=True)).groupby("label")["code"].mean().items()},
        "split_sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "overlap_train_test": int(len(set(train.text_clean) & set(test.text_clean))),
    }
    (config.REPORTS_DIR / "eda.json").write_text(json.dumps(eda, ensure_ascii=False, indent=2))

    # --- графики ---
    ru = raw["label"].value_counts().rename(index=RU).sort_values()  # рабочая выборка (63 210)
    fig, ax = plt.subplots(figsize=(8, 5))
    ru.plot.barh(ax=ax, color="#4C72B0")
    ax.set_ylabel("")
    ax.set_xlabel("Количество вопросов")
    ax.set_title("Распределение разделов в рабочей выборке")
    for i, v in enumerate(ru.values):
        ax.text(v + 50, i, f"{v:,}".replace(",", " "), va="center", fontsize=8)
    ax.set_xlim(0, ru.max() * 1.15)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "class_distribution.png")
    plt.close(fig)

    if source is None:  # в Docker/CI статистика исходного датасета не нужна — только выборки
        return
    full = pd.Series(source["label_counts_full"]).rename(index=RU).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    full.plot.barh(ax=ax, color="#8C8C8C")
    ax.set_ylabel("")
    ax.set_xlabel("Количество вопросов")
    ax.set_title("Распределение разделов в исходном датасете\n(вопросы с однозначным разделом)")
    for i, v in enumerate(full.values):
        ax.text(v + 500, i, f"{v:,}".replace(",", " "), va="center", fontsize=8)
    ax.set_xlim(0, full.max() * 1.18)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "class_distribution_full.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(lengths_words.clip(upper=400), bins=60, color="#55A868")
    ax.set_xlabel("Длина вопроса (заголовок + текст), слов; значения > 400 объединены")
    ax.set_ylabel("Количество вопросов")
    ax.set_title("Распределение длины вопросов")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "length_hist.png")
    plt.close(fig)

    order = data.groupby("label")["text_clean"].apply(lambda s: s.str.split().str.len().median()).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot([data.loc[data.label == c, "text_clean"].str.split().str.len() for c in order.index],
               orientation="horizontal", showfliers=False)
    ax.set_yticklabels([RU[c] for c in order.index])
    ax.set_xlabel("Длина вопроса, слов")
    ax.set_title("Длина вопросов по разделам")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "length_by_class.png")
    plt.close(fig)

    nt = pd.Series(source["sections_per_question"])
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    nt.plot.bar(ax=ax, color="#C44E52", rot=0)
    ax.set_xlabel("Число разделов, к которым относятся теги вопроса")
    ax.set_ylabel("Вопросов")
    ax.set_title("Однозначность тегов в исходном датасете")
    for i, v in enumerate(nt.values):
        ax.text(i, v + 3000, f"{v:,}".replace(",", " "), ha="center", fontsize=8)
    ax.set_ylim(0, nt.max() * 1.15)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "topics_per_message.png")
    plt.close(fig)

    years = pd.Series(eda["raw"]["years"])
    fig, ax = plt.subplots(figsize=(8, 3.5))
    years.plot.bar(ax=ax, color="#8172B2", rot=0)
    ax.set_xlabel("Год публикации вопроса")
    ax.set_ylabel("Вопросов")
    ax.set_title("Распределение вопросов рабочей выборки по годам")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "years.png")
    plt.close(fig)

    write_passport(eda)
    print(json.dumps({k: v for k, v in eda["processed"].items()}, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in eda["raw"].items()}, ensure_ascii=False))


def write_passport(eda: dict) -> None:
    r, p, s = eda["raw"], eda["processed"], eda["source"]
    lines = [
        "# Паспорт датасета",
        "",
        "| Параметр | Значение |",
        "|---|---|",
        "| Название | ru_stackoverflow (IlyaGusev/ru_stackoverflow) |",
        "| Источник | https://huggingface.co/datasets/IlyaGusev/ru_stackoverflow |",
        "| Происхождение | вопросы форума ru.stackoverflow.com с тегами, ответами и комментариями |",
        "| Лицензия | CC BY-SA (как у исходного сайта) |",
        "| Язык / модальность | русский (с фрагментами программного кода) / текст |",
        f"| Объём исходный | {s['questions_total']} вопросов |",
        f"| Рабочая выборка | {r['rows']} вопросов, до {config.MAX_PER_CLASS} на раздел, seed={config.RANDOM_STATE} |",
        f"| SHA-256 рабочей выборки | `{r['sha256']}` |",
        f"| Пропуски | {sum(r['missing'].values())} |",
        f"| Дубликаты | точные: {r['exact_duplicates']}, после нормализации удалено: {p['removed_duplicates']} |",
        f"| Доля вопросов с кодом | {r['share_with_code']} |",
        f"| Объём после предобработки | {p['rows']} вопросов, {p['classes']} разделов |",
        f"| Средняя длина | {p['length_chars']['mean']} симв., {p['length_words']['mean']} слов |",
        f"| Разбиение | train {p['split_sizes']['train']} / val {p['split_sizes']['val']} / test {p['split_sizes']['test']} |",
    ]
    (config.REPORTS_DIR / "dataset_passport.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
