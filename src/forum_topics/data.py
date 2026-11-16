"""Загрузка, очистка и разбиение датасета.

Исходный датасет многометочный (каждой теме соответствует оценка 0..1).
Для задачи категоризации тем обсуждений он приводится к однометочному виду:
* сообщения ровно с одной темой (оценка >= LABEL_THRESHOLD) получают метку этой темы;
* сообщения без тем получают метку ``none`` («Общие обсуждения»);
* сообщения с несколькими темами исключаются (неоднозначная разметка).
"""
from __future__ import annotations

import re

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Нормализация текста сообщения: нижний регистр, ё->е, удаление ссылок и служебных токенов."""
    if not isinstance(text, str):
        return ""
    text = text.replace("NUMBER", " 0 ")
    text = text.lower().replace("ё", "е")
    text = _URL_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def load_raw(path=config.RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(config.TOPIC_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"В датасете нет столбцов: {sorted(missing)}")
    return df


def to_single_label(df: pd.DataFrame, threshold: float = config.LABEL_THRESHOLD) -> pd.DataFrame:
    """Перевод многометочной разметки в однометочную (см. описание модуля)."""
    flags = df[config.TOPIC_COLUMNS] >= threshold
    n_topics = flags.sum(axis=1)
    out = df.loc[n_topics <= 1, ["text"]].copy()
    sub = flags.loc[out.index]
    out["label"] = sub.idxmax(axis=1).where(n_topics.loc[out.index] == 1, config.NONE_LABEL)
    out["n_topics_raw"] = n_topics.loc[out.index]
    return out.reset_index(drop=True)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Полная предобработка: однометочность, очистка, удаление пустых и дубликатов."""
    data = to_single_label(df)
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
        pd.read_csv(config.PROCESSED_DIR / f"{name}.csv") for name in ("train", "val", "test")
    )
