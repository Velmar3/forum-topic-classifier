"""Обёртка над обученной моделью для инференса и интерпретации предсказаний."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from . import config
from .data import clean_text


@dataclass
class Prediction:
    label: str
    label_ru: str
    confidence: float
    top: list[dict]


class TopicPredictor:
    def __init__(self, model_path: Path | str = config.MODEL_PATH):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Модель не найдена: {self.model_path}. Запустите `python scripts/train.py`."
            )
        self.pipeline = joblib.load(self.model_path)
        self.classes = list(self.pipeline.classes_)
        self._names = None

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.pipeline.predict_proba([clean_text(t) for t in texts])

    def predict(self, texts: list[str], top_k: int = 3) -> list[Prediction]:
        proba = self.predict_proba(texts)
        results = []
        for row in proba:
            order = np.argsort(row)[::-1][:top_k]
            top = [
                {"label": self.classes[i], "label_ru": config.LABELS_RU[self.classes[i]],
                 "probability": round(float(row[i]), 4)}
                for i in order
            ]
            results.append(Prediction(top[0]["label"], top[0]["label_ru"],
                                      top[0]["probability"], top))
        return results

    def explain(self, text: str, label: str | None = None, n: int = 8) -> list[dict]:
        """Вклад признаков (слов и символьных n-грамм) в решение для класса ``label``.

        Для линейной модели вклад признака = tf-idf значение * усреднённый по фолдам
        калибровки вес LinearSVC; это точная декомпозиция решающей функции.
        """
        vec = self.pipeline.named_steps["tfidf"]
        clf = self.pipeline.named_steps["clf"]
        x = vec.transform([clean_text(text)]).tocsr()
        if label is None:
            label = self.predict([text])[0].label
        idx = self.classes.index(label)
        coefs = np.mean([c.estimator.coef_[idx] for c in clf.calibrated_classifiers_], axis=0)
        if self._names is None:  # имена признаков вычисляются один раз и кэшируются
            self._names = vec.get_feature_names_out()
        names = self._names
        nz = x.indices
        contrib = x.data * coefs[nz]
        order = np.argsort(contrib)[::-1][:n]
        out = []
        for i in order:
            if contrib[i] <= 0:
                continue
            kind, feat = names[nz[i]].split("__", 1)
            out.append({"feature": feat, "type": "слово" if kind == "word" else "символы",
                        "weight": round(float(contrib[i]), 4)})
        return out
