import pandas as pd

from forum_topics import config
from forum_topics.data import clean_text, prepare, split, to_single_label


def make_df():
    rows = []
    for i in range(40):
        r = {c: 0.0 for c in config.TOPIC_COLUMNS}
        topic = ["religion", "drugs", None, "gambling"][i % 4]
        if topic:
            r[topic] = 1.0
        r["text"] = f"сообщение номер {i} про {topic or 'жизнь'}"
        rows.append(r)
    multi = {c: 0.0 for c in config.TOPIC_COLUMNS}
    multi.update(religion=1.0, politics=1.0, text="религия и политика")
    rows.append(multi)
    return pd.DataFrame(rows)


def test_clean_text():
    assert clean_text("  Ёлка   NUMBER  http://x.ru ") == "елка 0"
    assert clean_text(None) == ""


def test_single_label_conversion():
    out = to_single_label(make_df())
    assert "религия и политика" not in set(out.text)  # многометочные исключены
    assert set(out.label) == {"religion", "drugs", "none", "gambling"}


def test_split_is_disjoint_and_stratified():
    data = prepare(make_df())
    train, val, test = split(data)
    assert len(train) + len(val) + len(test) == len(data)
    assert not set(train.text_clean) & set(test.text_clean)
    assert set(test.label) == set(data.label)
