"""Определения моделей: baseline и кандидаты на роль основной модели."""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from . import config


def word_tfidf(**kw) -> TfidfVectorizer:
    params = dict(ngram_range=(1, 2), min_df=2, sublinear_tf=True, token_pattern=r"(?u)\b\w+\b")
    params.update(kw)
    return TfidfVectorizer(**params)


def char_tfidf(**kw) -> TfidfVectorizer:
    params = dict(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                  max_features=300_000)
    params.update(kw)
    return TfidfVectorizer(**params)


def features() -> FeatureUnion:
    return FeatureUnion([("word", word_tfidf()), ("char", char_tfidf())])


def baseline_majority() -> Pipeline:
    """Baseline 0: предсказание самого частого класса."""
    return Pipeline([("tfidf", word_tfidf()), ("clf", DummyClassifier(strategy="most_frequent"))])


def baseline_nb() -> Pipeline:
    """Baseline 1: TF-IDF по словам + наивный байесовский классификатор."""
    return Pipeline([("tfidf", word_tfidf()), ("clf", ComplementNB(alpha=0.3))])


def logreg_word(C: float = 10.0) -> Pipeline:
    return Pipeline([
        ("tfidf", word_tfidf()),
        ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced")),
    ])


def logreg_word_char(C: float = 10.0) -> Pipeline:
    return Pipeline([
        ("tfidf", features()),
        ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced")),
    ])


def sgd_word_char(alpha: float = 1e-5) -> Pipeline:
    return Pipeline([
        ("tfidf", features()),
        ("clf", SGDClassifier(loss="modified_huber", alpha=alpha, class_weight="balanced",
                              max_iter=50, random_state=config.RANDOM_STATE)),
    ])


def svc_word_char(C: float = 0.5) -> Pipeline:
    return Pipeline([("tfidf", features()), ("clf", LinearSVC(C=C, class_weight="balanced"))])


def calibrated_svc(C: float = 0.25) -> Pipeline:
    """Основная модель: TF-IDF (слова + символьные n-граммы) + LinearSVC с калибровкой
    вероятностей (нужна для вывода уверенности модели в API и интерфейсе)."""
    svc = LinearSVC(C=C, class_weight="balanced")
    return Pipeline([
        ("tfidf", features()),
        ("clf", CalibratedClassifierCV(svc, method="sigmoid", cv=3)),
    ])


CANDIDATES = {
    "majority": baseline_majority,
    "tfidf_nb": baseline_nb,
    "tfidf_logreg_word": logreg_word,
    "tfidf_logreg_word_char": logreg_word_char,
    "tfidf_sgd_word_char": sgd_word_char,
    "tfidf_svc_word_char": svc_word_char,
}
