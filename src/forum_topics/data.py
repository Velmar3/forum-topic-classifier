"""Загрузка, разметка, очистка и разбиение данных.

Источник — вопросы форума ru.stackoverflow.com (датасет IlyaGusev/ru_stackoverflow).
Раздел форума определяется по тегам вопроса (config.SECTION_TAGS):
* теги относятся ровно к одному разделу — вопрос получает метку этого раздела;
* ни один тег не относится к разделам — «Общие вопросы программирования» (general);
* теги относятся к нескольким разделам — вопрос исключается как неоднозначный;
* вопросы с тегом «1с» исключаются (слишком малочисленный раздел).
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_SPACE_RE = re.compile(r"\s+")
_CODE_RE = re.compile(r"\[/?code\]")


def clean_text(text: str) -> str:
    """Нормализация текста: нижний регистр, ё->е, удаление ссылок и служебных маркеров кода."""
    if not isinstance(text, str):
        return ""
    text = _CODE_RE.sub(" ", text)
    text = text.lower().replace("ё", "е")
    text = _URL_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def sections_of(tags: str | list[str]) -> set[str]:
    if isinstance(tags, str):
        tags = [t for t in tags.split("|") if t]
    return {config.TAG_TO_SECTION[t] for t in tags if t in config.TAG_TO_SECTION}


def label_from_tags(tags) -> str | None:
    """Метка раздела по тегам; None — если теги относятся к нескольким разделам."""
    tag_list = tags.split("|") if isinstance(tags, str) else list(tags)
    if config.EXCLUDED_TAGS & set(tag_list):
        return None
    secs = sections_of(tag_list)
    if not secs:
        return config.GENERAL_LABEL
    if len(secs) == 1:
        return next(iter(secs))
    return None


def build_sample(parquet_files: list[Path], max_per_class: int = config.MAX_PER_CLASS,
                 seed: int = config.RANDOM_STATE) -> tuple[pd.DataFrame, dict]:
    """Формирование рабочей выборки из parquet-файлов исходного датасета (scripts/build_dataset.py)."""
    cols = ["question_id", "title", "text_markdown", "tags", "score", "answer_count", "views", "timestamp"]
    frames = []
    for f in parquet_files:
        df = pd.read_parquet(f, columns=cols)
        if not isinstance(df["tags"].iloc[0], str):  # в исходных файлах теги — список
            df["tags"] = df["tags"].map(lambda ts: "|".join(ts))
        frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    full["label"] = full["tags"].map(label_from_tags)
    n_sections = full["tags"].map(lambda t: len(sections_of(t)))
    stats = {
        "questions_total": int(len(full)),
        "sections_per_question": {int(k): int(v) for k, v in n_sections.value_counts().sort_index().items()},
        "label_counts_full": {k: int(v) for k, v in full["label"].value_counts().items()},
    }
    full = full[full["label"].notna()]
    sample = pd.concat([
        g.sample(n=min(len(g), max_per_class), random_state=seed)
        for _, g in full.groupby("label", sort=True)
    ]).copy()
    sample["text_markdown"] = sample["text_markdown"].str.slice(0, config.MAX_BODY_CHARS)
    sample["text"] = sample["title"].fillna("") + "\n" + sample["text_markdown"].fillna("")
    return sample.reset_index(drop=True), stats


def load_raw(path=config.RAW_PATH) -> pd.DataFrame:
    df = pd.read_parquet(path)
    missing = {"text", "label", "tags"} - set(df.columns)
    if missing:
        raise ValueError(f"В датасете нет столбцов: {sorted(missing)}")
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Предобработка: очистка, удаление пустых и дубликатов."""
    data = df.copy()
    data["text_clean"] = data["text"].map(clean_text)
    data = data[data["text_clean"].str.len() > 0]
    data = data.drop_duplicates(subset="text_clean").reset_index(drop=True)
    return data


def split(data: pd.DataFrame, seed: int = config.RANDOM_STATE):
    """Стратифицированное разбиение 70/15/15 на train/val/test."""
    train_val, test = train_test_split(
        data, test_size=config.TEST_SIZE, stratify=data["label"], random_state=seed
    )
    rel_val = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=rel_val, stratify=train_val["label"], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def load_splits():
    """Чтение сохранённых выборок (создаются скриптом scripts/prepare_data.py)."""
    return tuple(
        pd.read_parquet(config.PROCESSED_DIR / f"{name}.parquet") for name in ("train", "val", "test")
    )
