import pandas as pd

from forum_topics import config
from forum_topics.data import clean_text, label_from_tags, prepare, split


def make_df():
    rows = []
    tags = ["python|django", "php|mysql", "массивы", "java", "c#|wpf"]
    for i in range(50):
        t = tags[i % 5]
        rows.append({"text": f"Вопрос номер {i} про {t}", "tags": t, "label": label_from_tags(t),
                     "title": f"Вопрос {i}"})
    return pd.DataFrame(rows)


def test_clean_text():
    assert clean_text("  Ёлка [code] print() [/code] http://x.ru ") == "елка print()"
    assert clean_text(None) == ""


def test_label_from_tags():
    assert label_from_tags("python|python-3.x") == "python"
    assert label_from_tags("массивы|алгоритм") == config.GENERAL_LABEL
    assert label_from_tags("php|mysql") is None          # теги двух разделов — неоднозначно
    assert label_from_tags(["1с"]) is None                # исключённый тег
    assert label_from_tags(["android", "kotlin"]) == "mobile"


def test_split_is_disjoint_and_stratified():
    data = prepare(make_df().dropna(subset=["label"]))
    train, val, test = split(data)
    assert len(train) + len(val) + len(test) == len(data)
    assert not set(train.text_clean) & set(test.text_clean)
    assert set(test.label) == set(data.label)
