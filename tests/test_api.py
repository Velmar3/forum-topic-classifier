import pytest
from fastapi.testclient import TestClient

from forum_topics import config

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="модель не обучена")


@pytest.fixture(scope="module")
def client():
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict(client):
    r = client.post("/predict", json={"text": "какой пистолет купить для самообороны"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "weapons"
    assert len(body["top"]) == 3
    assert "X-Process-Time-ms" in r.headers


def test_empty_text_rejected(client):
    assert client.post("/predict", json={"text": "   "}).status_code == 422
    assert client.post("/predict", json={}).status_code == 422


def test_too_long_text_rejected(client):
    assert client.post("/predict", json={"text": "а" * 6000}).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json={"texts": ["казино и ставки", "молитва в храме"]})
    assert r.status_code == 200
    assert [x["label"] for x in r.json()] == ["gambling", "religion"]


def test_explain(client):
    r = client.post("/explain", json={"text": "молитва в храме"})
    assert r.status_code == 200 and r.json()["features"]


def test_classes(client):
    assert len(client.get("/classes").json()) == 19
