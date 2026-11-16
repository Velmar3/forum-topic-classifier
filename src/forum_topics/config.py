"""Общая конфигурация проекта: пути, константы, разделы форума."""
from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_PATH = DATA_DIR / "raw" / "ru_stackoverflow_sample.parquet"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_PATH = MODELS_DIR / "model.joblib"
BASELINE_PATH = MODELS_DIR / "baseline.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15
MAX_PER_CLASS = 6000      # ограничение объёма выборки на раздел (стратифицированная подвыборка)
MAX_BODY_CHARS = 2000     # длина текста вопроса, используемая моделью

# Основная метрика и её целевое значение (см. раздел 1 пояснительной записки)
TARGET_METRIC = "f1_macro"
TARGET_VALUE = 0.83

GENERAL_LABEL = "general"

# Разделы форума и теги ru.stackoverflow.com, по которым вопрос относится к разделу.
SECTION_TAGS: dict[str, list[str]] = {
    "python": ["python", "python-3.x", "django", "pandas", "pyqt5", "tkinter", "flask", "numpy",
               "python-2.7", "aiogram", "pygame", "selenium", "pyqt", "matplotlib", "scrapy",
               "pytelegrambotapi", "django-rest-framework", "sqlalchemy", "beautifulsoup", "asyncio"],
    "frontend": ["javascript", "jquery", "html", "css", "css3", "html5", "вёрстка", "bootstrap", "svg",
                 "reactjs", "vue.js", "typescript", "angular", "node.js", "ajax", "react-native", "canvas",
                 "webpack", "express", "vuejs2", "адаптивная-вёрстка", "dom", "sass", "less", "js", "анимация"],
    "php": ["php", "laravel", "yii2", "wordpress", "yii", "symfony", "opencart", "bitrix", "1с-битрикс",
            "modx", "joomla", "codeigniter", "composer"],
    "java": ["java", "spring", "hibernate", "spring-boot", "maven", "gradle", "javafx", "swing", "jpa",
             "java-8", "spring-mvc"],
    "dotnet": ["c#", "wpf", "winforms", ".net", "asp.net", "asp.net-mvc", "unity3d", "linq",
               "entity-framework", "asp.net-core", ".net-core", "xaml", "xamarin", "visual-studio"],
    "cpp": ["c++", "c", "qt", "winapi", "c++11", "stl", "указатели", "c++17", "opencv", "boost", "cmake",
            "arduino", "gcc"],
    "mobile": ["android", "android-studio", "kotlin", "ios", "swift", "xcode", "flutter", "dart",
               "objective-c", "firebase", "android-layout", "recyclerview", "swiftui"],
    "db": ["mysql", "sql", "postgresql", "sql-server", "sqlite", "oracle", "mongodb", "база-данных",
           "запрос", "plsql", "t-sql", "redis", "clickhouse"],
    "sysadmin": ["linux", "ubuntu", "windows", "bash", "nginx", "apache", "docker", "debian", "centos",
                 "сервер", "сеть", ".htaccess", "powershell", "cmd", "ssh", "настройка", "kubernetes",
                 "git", "github"],
    "delphi": ["delphi", "pascal", "lazarus", "freepascal"],
}
# Вопросы по платформе 1С исключаются: их слишком мало (330) для отдельного раздела
EXCLUDED_TAGS = {"1с"}
TAG_TO_SECTION = {t: s for s, tags in SECTION_TAGS.items() for t in tags}

# Машинное имя раздела -> название раздела форума (для интерфейса и отчётов)
LABELS_RU: dict[str, str] = {
    "python": "Python",
    "frontend": "Веб-фронтенд (JS, HTML, CSS)",
    "php": "PHP и CMS",
    "java": "Java",
    "dotnet": "C# и .NET",
    "cpp": "C и C++",
    "mobile": "Мобильная разработка",
    "db": "Базы данных и SQL",
    "sysadmin": "ОС и администрирование",
    "delphi": "Delphi и Pascal",
    "general": "Общие вопросы программирования",
}
