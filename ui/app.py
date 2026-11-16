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

st.set_page_config(page_title="Категоризация тем форума", page_icon="🗂️", layout="centered")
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


with st.sidebar:
    st.subheader("Состояние сервиса")
    code, data = api_get("/health")
    if code == 200:
        st.success(f"API доступен, версия {data.get('version')}")
    else:
        st.error(f"API недоступен: {data}")
    st.write(f"Адрес API: `{API_URL}`")
    top_k = st.slider("Сколько тем показать", 1, 5, 3)

tab_one, tab_batch = st.tabs(["Одно сообщение", "Пакет сообщений"])

EXAMPLES = [
    "Как в pandas сгруппировать DataFrame по столбцу и посчитать среднее значение?",
    "Почему при нажатии на кнопку не срабатывает обработчик onclick? Использую addEventListener",
    "Как написать запрос SELECT с JOIN двух таблиц и сортировкой по дате?",
    "После обновления Ubuntu перестал запускаться nginx, в логах ошибка bind() to 0.0.0.0:80 failed",
    "Как реализовать решето Эратосфена для поиска простых чисел до N? Какая у него сложность?",
]

with tab_one:
    example = st.selectbox("Пример сообщения", ["— свой текст —"] + EXAMPLES)
    text = st.text_area("Текст сообщения (заголовок и текст вопроса)", value="" if example.startswith("—") else example, height=160)
    if st.button("Определить тему", type="primary"):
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
                st.error(f"Ошибка {code}: {res.get('detail')}")

with tab_batch:
    raw = st.text_area("Сообщения (по одному в строке, до 100)", height=180)
    if st.button("Классифицировать пакет"):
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
                }), hide_index=True, use_container_width=True, column_config={
                    "Сообщение": st.column_config.TextColumn(width="large"),
                    "Раздел": st.column_config.TextColumn(width="medium"),
                    "Уверенность": st.column_config.NumberColumn(width="small", format="%.2f"),
                })
            elif code is None:
                st.error(f"Нет связи с API: {res}")
            else:
                st.error(f"Ошибка {code}: {res.get('detail')}")
