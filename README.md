# Автоматическая категоризация тем обсуждений на тематическом форуме

Курсовая работа по дисциплине «Прикладные интеллектуальные системы».

Система определяет, к какому тематическому разделу форума относится сообщение пользователя
(19 разделов: «Религия», «Политика», «Азартные игры», «Оружие», «Общие обсуждения» и др.),
возвращает уверенность модели и признаки, повлиявшие на решение. Результат используется
для автоматической маршрутизации сообщений по разделам и модераторам.

* **Подход:** классическое машинное обучение — TF-IDF (словесные 1–2-граммы + символьные 2–5-граммы)
  + линейный SVM (LinearSVC) с калибровкой вероятностей.
* **Baseline:** предсказание самого частого класса; TF-IDF + наивный байесовский классификатор.
* **Основная метрика:** macro-F1, целевое значение ≥ 0,80.

## Результаты (тестовая выборка, 4 492 сообщения)

| Модель | macro-F1 | Accuracy | weighted-F1 | Top-3 accuracy |
|---|---|---|---|---|
| Baseline: самый частый класс | 0,012 | 0,129 | 0,029 | 0,231 |
| Baseline: TF-IDF + Naive Bayes | 0,740 | 0,759 | 0,743 | 0,871 |
| **Основная: TF-IDF (слова+символы) + LinearSVC** | **0,840** | **0,848** | **0,850** | **0,956** |

Целевое значение macro-F1 ≥ 0,80 достигнуто. Подробности — `reports/test_metrics.json`,
графики — `reports/figures/`.

## Данные

[Russian Sensitive Topics](https://github.com/s-nlp/inappropriate-sensitive-topics), версия 3
(Skoltech NLP, лицензия CC BY-NC-SA 4.0): 33 303 сообщения форума 2ch.hk и сервиса
«Ответы Mail.ru», размеченные краудсорсингом по 18 темам. Многометочная разметка приводится к
однометочной (сообщения с несколькими темами исключаются, сообщения без темы образуют класс
«Общие обсуждения»). Паспорт датасета — `reports/dataset_passport.md`.

> Внимание: исходные тексты содержат ненормативную лексику.

## Структура репозитория

```
├── api/main.py              REST API (FastAPI): /health, /predict, /predict/batch, /explain, /classes, /model/info
├── ui/app.py                веб-интерфейс (Streamlit), работает через REST API
├── src/forum_topics/        пакет: конфигурация, данные, модели, метрики, инференс
├── scripts/
│   ├── prepare_data.py      предобработка, разбиение, EDA, паспорт датасета
│   ├── experiments.py       сравнение моделей и подбор гиперпараметров (валидация)
│   ├── train.py             обучение baseline и основной модели
│   ├── evaluate.py          оценка на тесте, анализ ошибок, устойчивость, интерпретация
│   └── benchmark.py         замер производительности API
├── data/raw/                исходный датасет (SHA-256 в паспорте)
├── data/processed/          train / val / test (70/15/15, стратифицированно, seed=42)
├── models/                  артефакты модели (model.joblib создаётся train.py), model_meta.json
├── reports/                 метрики, журнал экспериментов, графики, скриншоты
├── tests/                   модульные тесты и тесты API (pytest)
├── docs/note/               исходники пояснительной записки и сборщик .docx (make.sh)
├── docs/diagrams/           диаграммы (развёртывание, пайплайн, варианты использования)
├── docs/graphics/           графический материал (листы А4 с основной надписью)
├── docs/presentation/       сборщик презентации (.pptx)
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml CI: тесты + сборка и проверка Docker-образа
```

## Запуск

### Вариант 1 — Docker (одной командой)

```bash
docker compose up --build
```

* API и документация OpenAPI: http://localhost:8000/docs
* Веб-интерфейс: http://localhost:8501

Журнал запросов (JSON Lines, с временем обработки) сохраняется в `logs/requests.jsonl`.

### Вариант 2 — локально (Python 3.11+)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt

python scripts/prepare_data.py      # можно пропустить: data/processed уже в репозитории
python scripts/train.py             # обучение (~20 с), создаёт models/model.joblib
python scripts/evaluate.py          # оценка на тесте

uvicorn api.main:app --port 8000    # терминал 1
streamlit run ui/app.py             # терминал 2
```

Тесты: `pytest -v`. Повтор экспериментов: `python scripts/experiments.py`.
Замер производительности: `python scripts/benchmark.py --pid <PID процесса uvicorn>`.

## Пример запроса к API

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Поставил всю зарплату на ставки в БК и всё проиграл", "top_k": 3}'
```

```json
{"label": "gambling", "label_ru": "Азартные игры", "confidence": 0.852,
 "top": [{"label": "gambling", "label_ru": "Азартные игры", "probability": 0.852}, ...],
 "model_version": "1.0.0"}
```

## Воспроизводимость

* фиксированный `random_state = 42` для разбиения и моделей;
* контрольная сумма исходных данных и модели — `models/model_meta.json`, `reports/dataset_passport.md`;
* все запуски экспериментов — `reports/experiments.csv`;
* модель обучается при сборке Docker-образа из версионированных данных.
