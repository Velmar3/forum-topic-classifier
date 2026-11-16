"""Этап 2 (шаг 0): формирование рабочей выборки из исходного датасета ru_stackoverflow.

Исходные данные: https://huggingface.co/datasets/IlyaGusev/ru_stackoverflow
(файлы refs/convert/parquet: default/train/0000.parquet ... 0005.parquet, 437 604 вопроса).
Запуск: python scripts/build_dataset.py путь/к/папке/с/parquet
Результат: data/raw/ru_stackoverflow_sample.parquet, reports/source_stats.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forum_topics import config  # noqa: E402
from forum_topics.data import build_sample  # noqa: E402


def main(src_dir: str) -> None:
    files = sorted(Path(src_dir).glob("*.parquet"))
    if not files:
        raise SystemExit(f"В {src_dir} нет parquet-файлов")
    sample, stats = build_sample(files)
    stats["sample_size"] = int(len(sample))
    stats["sample_label_counts"] = {k: int(v) for k, v in sample["label"].value_counts().items()}
    config.RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample[["question_id", "title", "text", "tags", "label", "score", "answer_count", "views",
            "timestamp"]].to_parquet(config.RAW_PATH, compression="zstd", index=False)
    (config.REPORTS_DIR / "source_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/source")
