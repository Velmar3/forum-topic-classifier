import pytest

from forum_topics import config
from forum_topics import models as M


def test_pipeline_fits_toy_data():
    texts = ["казино ставки покер", "ставки на спорт бк", "бог церковь молитва",
             "храм батюшка вера", "пистолет патроны ружье", "автомат стрельба пуля"] * 5
    labels = ["gambling", "gambling", "religion", "religion", "weapons", "weapons"] * 5
    model = M.calibrated_svc().set_params(tfidf__word__min_df=1, tfidf__char__min_df=1)
    model.fit(texts, labels)
    assert model.predict(["покер и казино"])[0] == "gambling"
    proba = model.predict_proba(["церковь"])
    assert abs(proba.sum() - 1) < 1e-6


@pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="модель не обучена")
def test_trained_model_predicts():
    from forum_topics.predictor import TopicPredictor
    p = TopicPredictor()
    res = p.predict(["поставил все деньги на ставки в казино"])[0]
    assert res.label == "gambling"
    assert 0 <= res.confidence <= 1
    assert len(res.top) == 3
    assert p.explain("поставил все деньги на ставки в казино")
