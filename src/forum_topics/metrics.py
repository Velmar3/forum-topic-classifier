"""Расчёт метрик качества классификации."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score, top_k_accuracy_score)


def compute(y_true, y_pred, proba=None, classes=None) -> dict:
    """Основная метрика — macro-F1; дополнительные — accuracy, weighted-F1,
    macro-precision, macro-recall, balanced accuracy и (при наличии вероятностей) top-3 accuracy."""
    res = {
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }
    if proba is not None and classes is not None:
        res["top3_accuracy"] = top_k_accuracy_score(y_true, proba, k=3, labels=classes)
    return {k: float(np.round(v, 4)) for k, v in res.items()}
