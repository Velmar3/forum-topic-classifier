"""График сравнения моделей и подбора гиперпараметра C по журналу reports/experiments.csv."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from forum_topics import config  # noqa: E402
from forum_topics.plotstyle import COLORS, COMMA, WIDTH, num, setup  # noqa: E402

NAMES = {"majority": "Самый частый класс", "tfidf_nb": "TF-IDF (слова) +\nComplement NB",
         "tfidf_logreg_word": "TF-IDF (слова) +\nлогистическая регрессия", "tfidf_logreg_word_char": "TF-IDF (слова+символы) +\nлогистическая регрессия",
         "tfidf_sgd_word_char": "TF-IDF (слова+символы) +\nSGD", "tfidf_svc_word_char": "TF-IDF (слова+символы) +\nLinearSVC"}



def main() -> None:
    setup()
    d = pd.read_csv(config.REPORTS_DIR / "experiments.csv")
    c = d[d.stage == "compare"]
    fig, ax = plt.subplots(2, 1, figsize=(WIDTH, 7.6), gridspec_kw={"height_ratios": [1.4, 1]})
    colors = [COLORS["dummy"], COLORS["baseline"], COLORS["baseline"], COLORS["main"], COLORS["main"], COLORS["main"]]
    ax[0].barh(range(len(c)), c.f1_macro, color=colors[:len(c)])
    ax[0].set_yticks(range(len(c)), [NAMES[m] for m in c.model])
    ax[0].set_xlim(0, 1.15)
    ax[0].set_xlabel("macro-F1 (валидация)")
    for i, v in enumerate(c.f1_macro):
        ax[0].text(v + 0.01, i, num(v), va="center", fontsize=11)
    ax[0].set_title("а) сравнение моделей")
    for model, style, label in (("tfidf_svc_word_char", "o-", "LinearSVC"), ("tfidf_logreg_word_char", "s--", "Логистическая регрессия")):
        t = d[(d.stage == "tuning") & (d.model == model)]
        ax[1].plot([json.loads(p)["C"] for p in t.params], t.f1_macro, style, label=label)
    ax[1].set_xscale("log")
    ax[1].set_xlabel("Параметр регуляризации C")
    ax[1].set_ylabel("macro-F1 (валидация)")
    ax[1].legend(loc="center right")
    ax[1].set_title("б) подбор параметра C")
    ax[0].xaxis.set_major_formatter(COMMA)
    ax[1].yaxis.set_major_formatter(COMMA)
    ax[1].xaxis.set_major_formatter(COMMA)
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "model_comparison_val.png")


if __name__ == "__main__":
    main()
