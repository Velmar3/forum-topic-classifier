"""REST API сервиса категоризации тем обсуждений форума (FastAPI).

Запуск: uvicorn api.main:app --host 0.0.0.0 --port 8000
Документация OpenAPI: http://localhost:8000/docs
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forum_topics import __version__, config  # noqa: E402
from forum_topics.predictor import TopicPredictor  # noqa: E402

MAX_TEXT_LEN = 5000
MAX_BATCH = 100
LOG_DIR = Path(os.getenv("LOG_DIR", config.ROOT_DIR / "logs"))
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("forum_topics.api")
request_log = logging.getLogger("forum_topics.requests")
request_log.propagate = False
_handler = logging.FileHandler(LOG_DIR / "requests.jsonl", encoding="utf-8")
_handler.setFormatter(logging.Formatter("%(message)s"))
request_log.addHandler(_handler)
request_log.setLevel(logging.INFO)

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = os.getenv("MODEL_PATH", str(config.MODEL_PATH))
    try:
        state["predictor"] = TopicPredictor(model_path)
        logger.info("Модель загружена: %s", model_path)
    except FileNotFoundError as exc:
        logger.error(str(exc))
        state["predictor"] = None
    yield
    state.clear()


app = FastAPI(
    title="Forum Topic Classifier API",
    description="Автоматическая категоризация тем обсуждений на тематическом форуме (разделы форума программистов).",
    version=__version__,
    lifespan=lifespan,
)


# ---------- схемы ----------
class PredictRequest(BaseModel):
    text: str = Field(..., description="Текст сообщения форума", examples=["Как в pandas сгруппировать DataFrame по столбцу?"])
    top_k: int = Field(3, ge=1, le=11, description="Сколько наиболее вероятных тем вернуть")

    @field_validator("text")
    @classmethod
    def not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Текст сообщения не должен быть пустым")
        if len(v) > MAX_TEXT_LEN:
            raise ValueError(f"Длина текста превышает {MAX_TEXT_LEN} символов")
        return v


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=MAX_BATCH)
    top_k: int = Field(1, ge=1, le=11)

    @field_validator("texts")
    @classmethod
    def check_texts(cls, v: list[str]) -> list[str]:
        for i, t in enumerate(v):
            if not t or not t.strip():
                raise ValueError(f"Текст №{i} пустой")
            if len(t) > MAX_TEXT_LEN:
                raise ValueError(f"Текст №{i} длиннее {MAX_TEXT_LEN} символов")
        return v


class TopicScore(BaseModel):
    label: str
    label_ru: str
    probability: float


class PredictResponse(BaseModel):
    label: str
    label_ru: str
    confidence: float
    top: list[TopicScore]
    model_version: str


class ExplainResponse(PredictResponse):
    features: list[dict]


# ---------- служебное ----------
def get_predictor() -> TopicPredictor:
    predictor = state.get("predictor")
    if predictor is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return predictor


def _parse_body(body: bytes):
    """Тело запроса для журнала: JSON-объект (если разбирается) или усечённая строка."""
    if not body:
        return None
    try:
        return json.loads(body)
    except ValueError:
        return body.decode("utf-8", errors="replace")[:1000]


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = str(uuid.uuid4())
    start = time.perf_counter()
    body = await request.body()
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    record = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "request_id": request_id,
        "method": request.method,
        "path": request.url.path,
        "status": response.status_code,
        "latency_ms": elapsed,
        "request": _parse_body(body),
        "response": getattr(request.state, "log_response", None),
    }
    request_log.info(json.dumps(record, ensure_ascii=False))
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-ms"] = str(elapsed)
    return response


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    logger.exception("Необработанная ошибка: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Внутренняя ошибка сервера"})


# ---------- эндпоинты ----------
@app.get("/health", tags=["service"])
def health():
    """Проверка состояния сервиса."""
    ok = state.get("predictor") is not None
    return JSONResponse(status_code=200 if ok else 503,
                        content={"status": "ok" if ok else "model_not_loaded", "version": __version__})


@app.get("/model/info", tags=["service"])
def model_info():
    """Сведения о загруженной модели."""
    meta_path = config.MODELS_DIR / "model_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return {"version": __version__, "classes": get_predictor().classes, "meta": meta}


@app.get("/classes", tags=["service"])
def classes():
    """Список разделов (классов) форума."""
    return [{"label": k, "label_ru": v} for k, v in config.LABELS_RU.items()]


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(req: PredictRequest, request: Request):
    """Определение темы одного сообщения."""
    p = get_predictor().predict([req.text], top_k=req.top_k)[0]
    request.state.log_response = {"label": p.label, "confidence": p.confidence}
    return PredictResponse(label=p.label, label_ru=p.label_ru, confidence=p.confidence,
                           top=p.top, model_version=__version__)


@app.post("/predict/batch", response_model=list[PredictResponse], tags=["inference"])
def predict_batch(req: BatchRequest, request: Request):
    """Пакетная категоризация (до 100 сообщений)."""
    preds = get_predictor().predict(req.texts, top_k=req.top_k)
    request.state.log_response = [{"label": p.label, "confidence": p.confidence} for p in preds]
    return [PredictResponse(label=p.label, label_ru=p.label_ru, confidence=p.confidence,
                            top=p.top, model_version=__version__) for p in preds]


@app.post("/explain", response_model=ExplainResponse, tags=["inference"])
def explain(req: PredictRequest, request: Request):
    """Предсказание с объяснением: признаки, сильнее всего повлиявшие на выбор темы."""
    predictor = get_predictor()
    p = predictor.predict([req.text], top_k=req.top_k)[0]
    feats = predictor.explain(req.text, p.label)
    request.state.log_response = {"label": p.label, "confidence": p.confidence}
    return ExplainResponse(label=p.label, label_ru=p.label_ru, confidence=p.confidence,
                           top=p.top, model_version=__version__, features=feats)
