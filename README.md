# Автоматическая категоризация тем обсуждений на тематическом форуме

Курсовая работа по дисциплине «Прикладные интеллектуальные системы».

Система определяет, к какому тематическому разделу форума программистов относится вопрос
(11 разделов: «Python», «Веб-фронтенд», «PHP и CMS», «Java», «C# и .NET», «C и C++»,
«Мобильная разработка», «Базы данных и SQL», «ОС и администрирование», «Delphi и Pascal»,
«Общие вопросы программирования»), возвращает уверенность модели и признаки, повлиявшие на решение.
Результат используется для автоматической маршрутизации вопросов по разделам и экспертам.

* **Подход:** классическое машинное обучение — TF-IDF (словесные 1–2-граммы + символьные 2–5-граммы)
  + линейный SVM (LinearSVC) с калибровкой вероятностей.
* **Baseline:** предсказание самого частого класса; TF-IDF + наивный байесовский классификатор.
* **Основная метрика:** macro-F1, целевое значение ≥ 0,83.

## Результаты (тестовая выборка, 9 482 вопроса)

| Модель | macro-F1 | Accuracy | weighted-F1 | Top-3 accuracy |
|---|---|---|---|---|
| Baseline: самый частый класс | 0,016 | 0,095 | 0,017 | 0,285 |
| Baseline: TF-IDF + Naive Bayes | 0,791 | 0,800 | 0,789 | 0,940 |
| **Основная: TF-IDF (слова+символы) + LinearSVC** | **0,852** | **0,850** | **0,851** | **0,963** |

Целевое значение macro-F1 ≥ 0,83 достигнуто. Подробности — `reports/test_metrics.json`,
графики — `reports/figures/`.

## Данные

[ru_stackoverflow](https://huggingface.co/datasets/IlyaGusev/ru_stackoverflow) — 437 604 вопроса форума
ru.stackoverflow.com (2010–2022) с тегами. Раздел вопроса определяется по тегам автора
(словарь в `src/forum_topics/config.py`): теги одного раздела → метка раздела, нет тегов из словаря →
«Общие вопросы программирования», теги нескольких разделов → вопрос исключается.
Рабочая выборка — до 6 000 вопросов на раздел, 63 210 вопросов (`data/raw/ru_stackoverflow_sample.parquet`).
Паспорт датасета — `reports/dataset_passport.md`.

Пересоздать рабочую выборку из исходных файлов: скачать parquet-файлы датасета
(ветка `refs/convert/parquet`) в `data/source/` и выполнить `python scripts/build_dataset.py data/source`.

## Структура репозитория

```
├── api/main.py              REST API (FastAPI): /health, /predict, /predict/batch, /explain, /classes, /model/info
├── ui/app.py                веб-интерфейс (Streamlit), работает через REST API
├── src/forum_topics/        пакет: конфигурация, данные, модели, метрики, инференс
├── scripts/
│   ├── build_dataset.py     формирование рабочей выборки из исходного датасета
│   ├── prepare_data.py      предобработка, разбиение, EDA, паспорт датасета
│   ├── experiments.py       сравнение моделей и подбор гиперпараметров (валидация)
│   ├── train.py             обучение baseline и основной модели
│   ├── evaluate.py          оценка на тесте, анализ ошибок, устойчивость, интерпретация
│   └── benchmark.py         замер производительности API
├── data/raw/                исходный датасет (SHA-256 в паспорте)
├── data/processed/          train / val / test (создаются prepare_data.py; 70/15/15, seed=42)
├── models/                  артефакты модели (model.joblib создаётся train.py), model_meta.json
├── reports/                 метрики, журнал экспериментов, графики, скриншоты
├── tests/                   модульные тесты и тесты API (pytest)
├── docs/note/               исходники пояснительной записки и сборщик .docx (make.sh)
├── docs/diagrams/           диаграммы и схемы: исходники diagrams.net (.drawio) и экспорт .png/.svg
├── docs/graphics/           графический материал (листы А4 с основной надписью)
├── docs/presentation/       сборщик презентации (.pptx)
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml CI: тесты + сборка и проверка Docker-образа
```

## Запуск

### Вариант 1 — Docker (одной командой)

Нужен установленный и запущенный [Docker Desktop](https://www.docker.com/products/docker-desktop/).
Команды выполняются в консоли из корня репозитория:

```bash
docker compose up --build       # установка и первый запуск: сборка образа, подготовка данных,
                                # обучение модели (около 5–10 мин)
docker compose up -d            # запуск в фоне (консоль остаётся свободной)
docker compose stop             # остановка (контейнеры сохраняются)
docker compose start            # повторный запуск после остановки
docker compose logs -f          # просмотр журнала работы (выход – Ctrl+C)
docker compose ps               # состояние сервисов
docker compose down             # остановка и удаление контейнеров
docker compose down --rmi all   # полное удаление: контейнеры и собранный образ
docker compose up --build       # пересборка после изменения кода
```

Если система запущена без `-d`, остановить её можно сочетанием `Ctrl+C`.

После запуска:

* веб-интерфейс: http://localhost:8501
* API и документация OpenAPI: http://localhost:8000/docs

Журнал запросов (JSON Lines, с временем обработки) сохраняется в `logs/requests.jsonl`.

### Вариант 2 — локально (Python 3.12)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt

python scripts/prepare_data.py      # выборки train/val/test в data/processed
python scripts/train.py             # обучение (~3 мин), создаёт models/model.joblib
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
  -d '{"text": "Как в pandas сгруппировать DataFrame по столбцу и посчитать среднее?", "top_k": 3}'
```

```json
{"label": "python", "label_ru": "Python", "confidence": 0.897,
 "top": [{"label": "python", "label_ru": "Python", "probability": 0.897}, ...],
 "model_version": "1.0.0"}
```

## Воспроизводимость

* фиксированный `random_state = 42` для разбиения и моделей;
* контрольная сумма исходных данных и модели — `models/model_meta.json`, `reports/dataset_passport.md`;
* все запуски экспериментов — `reports/experiments.csv`;
* модель обучается при сборке Docker-образа из версионированных данных;
* графики пояснительной записки строятся скриптами `scripts/prepare_data.py`, `scripts/plot_experiments.py` и `scripts/evaluate.py` (каталог `reports/figures`);
* все рисунки пояснительной записки (кроме графической части) в порядке их следования можно построить в Google Colab блокнотом `notebooks/figures.ipynb` (Файл → Загрузить блокнот → «Выполнить все»); диаграммы редактируются в app.diagrams.net (файлы `docs/diagrams/*.drawio`);
* скриншоты интерфейса — `python scripts/screenshots.py` при запущенных API и интерфейсе.
