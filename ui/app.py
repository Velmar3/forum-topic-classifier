"""Демонстрационный веб-интерфейс (Streamlit), обращающийся к системе через REST API.

Запуск: streamlit run ui/app.py   (переменная API_URL, по умолчанию http://localhost:8000)
"""
from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
TIMEOUT = 10

st.set_page_config(page_title="Категоризация тем форума", page_icon="🗂️", layout="centered",
                   initial_sidebar_state="collapsed", menu_items={})
st.title("Категоризация тем обсуждений форума")
st.caption("Модель определяет раздел форума, к которому относится сообщение, "
           "и показывает уверенность и слова, повлиявшие на решение.")


def api_get(path: str):
    try:
        r = requests.get(f"{API_URL}{path}", timeout=TIMEOUT)
        return r.status_code, r.json()
    except requests.RequestException as exc:
        return None, str(exc)


def api_post(path: str, payload: dict):
    try:
        r = requests.post(f"{API_URL}{path}", json=payload, timeout=TIMEOUT)
        return r.status_code, r.json()
    except requests.RequestException as exc:
        return None, str(exc)


def error_text(res) -> str:
    """Текст ошибки API: для кода 422 – сообщения проверки входных данных без служебных префиксов."""
    detail = res.get("detail") if isinstance(res, dict) else res
    if isinstance(detail, list):
        return "; ".join(str(d.get("msg", d)).removeprefix("Value error, ") for d in detail)
    return str(detail)


# состояние сервиса показывается только при проблеме: модератору важно знать, что проверка недоступна
code, data = api_get("/health")
if code != 200:
    st.error(f"Сервис классификации недоступен ({API_URL}). Попробуйте позже или обратитесь к администратору.")

EXAMPLES = [
    "Как в pandas сгруппировать DataFrame по столбцу и посчитать среднее значение?",
    "Почему при нажатии на кнопку не срабатывает обработчик onclick? Использую addEventListener",
    "Как написать запрос SELECT с JOIN двух таблиц и сортировкой по дате?",
    "После обновления Ubuntu перестал запускаться nginx, в логах ошибка bind() to 0.0.0.0:80 failed",
    "Как реализовать решето Эратосфена для поиска простых чисел до N? Какая у него сложность?",
]
BATCH_EXAMPLE = "\n".join(EXAMPLES[:4] + [
    "Ошибка NullPointerException при обращении к полю объекта в Java",
    "Fragment пересоздаётся при повороте экрана в Android",
    "Как в Laravel сделать валидацию формы с загрузкой файла?",
    "Как в WPF привязать ObservableCollection к DataGrid?",
    "Утечка памяти при использовании указателей на структуры в C++",
    "Как в Delphi прочитать текстовый файл построчно в Memo?",
])


def use_example() -> None:
    choice = st.session_state.example
    st.session_state.text = "" if choice.startswith("—") else choice


def use_batch_example() -> None:
    st.session_state.batch = BATCH_EXAMPLE


tab_one, tab_batch = st.tabs(["Одно сообщение", "Пакет сообщений"])

with tab_one:
    st.selectbox("Пример сообщения", ["— свой текст —"] + EXAMPLES, key="example", on_change=use_example)
    text = st.text_area("Текст сообщения (заголовок и текст вопроса)", key="text", height=160)
    col_btn, col_k, _ = st.columns([2, 2, 3], vertical_alignment="bottom")
    with col_k:
        top_k = st.selectbox("Показать разделов", [1, 2, 3, 4, 5], index=2)
    with col_btn:
        run = st.button("Определить тему", type="primary")
    if run:
        if not text.strip():
            st.warning("Введите текст сообщения.")
        else:
            code, res = api_post("/explain", {"text": text, "top_k": top_k})
            if code == 200:
                st.subheader(f"Раздел: {res['label_ru']}")
                st.progress(min(max(res["confidence"], 0.0), 1.0),
                            text=f"Уверенность модели: {res['confidence']:.0%}")
                if res["confidence"] < 0.5:
                    st.info("Низкая уверенность — сообщение лучше передать модератору для ручной проверки.")
                df = pd.DataFrame(res["top"])[["label_ru", "probability"]]
                df.columns = ["Раздел", "Вероятность"]
                st.dataframe(df, hide_index=True, column_config={
                    "Вероятность": st.column_config.ProgressColumn(
                        "Вероятность", min_value=0.0, max_value=1.0, format="%.3f")})
                if res["features"]:
                    st.write("Признаки, повлиявшие на решение:")
                    st.dataframe(pd.DataFrame(res["features"]).rename(
                        columns={"feature": "Признак", "type": "Тип n-граммы", "weight": "Вклад"}), hide_index=True)
            elif code is None:
                st.error(f"Нет связи с API: {res}")
            else:
                st.error(f"Ошибка {code}: {error_text(res)}")

with tab_batch:
    st.button("Вставить пример пакета", on_click=use_batch_example)
    raw = st.text_area("Сообщения (по одному в строке, до 100)", key="batch", height=220)
    if st.button("Классифицировать пакет", type="primary"):
        texts = [t for t in raw.splitlines() if t.strip()]
        if not texts:
            st.warning("Введите хотя бы одно сообщение.")
        elif len(texts) > 100:
            st.warning("Не более 100 сообщений за раз.")
        else:
            code, res = api_post("/predict/batch", {"texts": texts, "top_k": 1})
            if code == 200:
                st.dataframe(pd.DataFrame({
                    "Сообщение": texts,
                    "Раздел": [r["label_ru"] for r in res],
                    "Уверенность": [round(r["confidence"], 3) for r in res],
                }), hide_index=True, width="stretch", column_config={
                    # ширина колонок в пикселях подобрана под ширину страницы, чтобы таблица не прокручивалась
                    "Сообщение": st.column_config.TextColumn(width=380),
                    "Раздел": st.column_config.TextColumn(width=210),
                    "Уверенность": st.column_config.NumberColumn(width=110, format="%.2f"),
                })
            elif code is None:
                st.error(f"Нет связи с API: {res}")
            else:
                st.error(f"Ошибка {code}: {error_text(res)}")
