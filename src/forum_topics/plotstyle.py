"""Единое оформление графиков для пояснительной записки.

Цвета и размер шрифта задаются здесь – чтобы перерисовать все графики в другом стиле,
достаточно изменить значения ниже и заново запустить скрипты (или блокнот notebooks/figures.ipynb).
"""
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

FONT_SIZE = 13          # графики рисуются в натуральную величину (ширина 16 см), строчные буквы ≈ 2,5 мм (СТП 01–2024, п. 2.5.8)
WIDTH = 6.3             # ширина графика, дюймы (16 см – ширина текста записки)
CMAP = "Blues"          # цветовая шкала матрицы ошибок
COLORS = {
    "main": "#4C72B0",      # основная модель и все одноцветные гистограммы (единый стиль)
    "baseline": "#DD8452",  # baseline-модели
    "dummy": "#BBBBBB",     # самый частый класс
    "source": "#4C72B0",    # исходный датасет
    "length": "#4C72B0",    # длины вопросов
    "tags": "#4C72B0",      # однозначность тегов
    "years": "#4C72B0",
}

# десятичная запятая на осях (0,85 вместо 0.85)
COMMA = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
SPACE = FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " "))  # 10 000 вместо 10000


def setup() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FONT_SIZE, "figure.dpi": 150, "savefig.dpi": 300,
                         "axes.titlesize": FONT_SIZE, "legend.fontsize": FONT_SIZE - 1})


def num(v: float, digits: int = 3) -> str:
    """Число с десятичной запятой для подписей на графике."""
    return f"{v:.{digits}f}".replace(".", ",")


def thousands(v: float) -> str:
    return f"{v:,.0f}".replace(",", " ")


WRAP = {"Общие вопросы программирования": "Общие вопросы\nпрограммирования",
        "Веб-фронтенд (JS, HTML, CSS)": "Веб-фронтенд\n(JS, HTML, CSS)",
        "ОС и администрирование": "ОС и админи-\nстрирование",
        "Мобильная разработка": "Мобильная\nразработка",
        "Базы данных и SQL": "Базы данных\nи SQL"}


def plot_confusion(cm, names, path) -> None:
    """Нормированная матрица ошибок (рисунок 6.1): подписи переносятся, числа – с десятичной запятой."""
    labels = [WRAP.get(n, n) for n in names]
    fig, ax = plt.subplots(figsize=(WIDTH, 6.9))
    im = ax.imshow(cm, cmap=CMAP, vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), labels, rotation=90, fontsize=FONT_SIZE - 3)
    ax.set_yticks(range(len(names)), labels, fontsize=FONT_SIZE - 3)
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j] >= 0.02:
                ax.text(j, i, f"{cm[i, j]:.2f}".replace(".", ","),
                        ha="center", va="center", fontsize=FONT_SIZE - 4,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("Предсказанный раздел")
    ax.set_ylabel("Истинный раздел")
    cbar = fig.colorbar(im, fraction=0.046, pad=0.03)
    cbar.ax.yaxis.set_major_formatter(COMMA)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
