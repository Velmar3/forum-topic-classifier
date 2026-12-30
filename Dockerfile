# Образ системы категоризации тем форума (API и веб-интерфейс используют один образ)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src/ src/
COPY api/ api/
COPY ui/ ui/
COPY .streamlit/ .streamlit/
COPY scripts/ scripts/
COPY data/ data/
COPY models/model_meta.json models/

# Выборки и модель создаются при сборке образа из версионированных данных (воспроизводимо, seed=42)
RUN python scripts/prepare_data.py && python scripts/train.py

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
