import pytest

from forum_topics import config
from forum_topics import models as M


def test_pipeline_fits_toy_data():
    texts = ["def main python import numpy", "django views python", "select from where join",
             "mysql запрос таблица", "public static void main java", "spring boot java class"] * 5
    labels = ["python", "python", "db", "db", "java", "java"] * 5
    model = M.calibrated_svc().set_params(tfidf__word__min_df=1, tfidf__char__min_df=1)
    model.fit(texts, labels)
    assert model.predict(["import numpy в python"])[0] == "python"
    proba = model.predict_proba(["select join"])
    assert abs(proba.sum() - 1) < 1e-6


@pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="модель не обучена")
def test_trained_model_predicts():
    from forum_topics.predictor import TopicPredictor
    p = TopicPredictor()
    res = p.predict(["Как в pandas сгруппировать DataFrame по столбцу и посчитать среднее?"])[0]
    assert res.label == "python"
    assert 0 <= res.confidence <= 1
    assert len(res.top) == 3
    assert p.explain("Как в pandas сгруппировать DataFrame по столбцу?")
