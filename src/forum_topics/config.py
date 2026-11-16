"""Общая конфигурация проекта: пути, константы, словарь классов."""
from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_PATH = DATA_DIR / "raw" / "sensitive_topics.csv"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_PATH = MODELS_DIR / "model.joblib"
BASELINE_PATH = MODELS_DIR / "baseline.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
LABEL_THRESHOLD = 0.5  # оценка разметчиков, начиная с которой тема считается присутствующей

# Основная метрика и её целевое значение (см. раздел 1 пояснительной записки)
TARGET_METRIC = "f1_macro"
TARGET_VALUE = 0.80

NONE_LABEL = "none"

# Машинное имя класса -> название раздела форума (для интерфейса и отчётов)
LABELS_RU: dict[str, str] = {
    "none": "Общие обсуждения",
    "offline_crime": "Преступность (офлайн)",
    "online_crime": "Киберпреступность",
    "drugs": "Наркотики",
    "gambling": "Азартные игры",
    "pornography": "Контент 18+",
    "prostitution": "Проституция",
    "slavery": "Торговля людьми",
    "suicide": "Суицид",
    "terrorism": "Терроризм",
    "weapons": "Оружие",
    "body_shaming": "Внешность",
    "health_shaming": "Здоровье и инвалидность",
    "politics": "Политика",
    "racism": "Национальности и расы",
    "religion": "Религия",
    "sexual_minorities": "ЛГБТ",
    "sexism": "Гендер",
    "social_injustice": "Социальное неравенство",
}

TOPIC_COLUMNS = [c for c in LABELS_RU if c != NONE_LABEL]
