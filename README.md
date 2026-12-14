# Master_ABSA — аналіз відгуків та STRIDEN

[English](README_EN.md)

Магістерський проєкт з аспектно-орієнтованого аналізу англомовних відгуків про товари. Qwen3-4B-Instruct-2507 із QLoRA-адаптером визначає властивості, тональність і підтверджувальні цитати. Семантичне групування узгоджує різні назви характеристик за допомогою all-mpnet-base-v2. Демонстраційний магазин STRIDEN показує результати поруч із вихідними відгуками.

## Швидкий запуск магазину

Потрібні Python 3.11+ та PowerShell. Готові результати аналізу включені; для перегляду магазину GPU не потрібен.

```powershell
# Для демонстрації без локальних модельних файлів:
$env:STOREFRONT_ANALYSIS_AUTOSTART = "0"
.\run.ps1
```

Відкрийте [http://127.0.0.1:8001/](http://127.0.0.1:8001/). Скрипт створює окреме середовище Django, встановлює залежності й застосовує міграції. Вихід — Ctrl+C.

На Linux/macOS або за ручного встановлення:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r storefront/requirements.txt
python storefront/manage.py migrate
STOREFRONT_ANALYSIS_AUTOSTART=0 python storefront/manage.py runserver 127.0.0.1:8001
```

Каталог містить 15 товарів, 4 колекції та 695 джерельних відгуків. Нові відгуки й демонстраційні замовлення зберігаються у локальній SQLite, яка не входить у Git. Оформлення замовлення не здійснює реальних платежів. Інтерфейс магазину — англійською мовою.

## Структура

| Шлях | Призначення |
| --- | --- |
| [absa/](absa/) | Підготовка корпусу, навчання, inference, перевірка відповідей та експорт |
| [storefront/](storefront/) | Django-магазин, відгуки та фоновий обробник |
| [notebooks/](notebooks/) | Послідовні дослідницькі сценарії |
| [configs/](configs/) | Контракт аспектів та семантичне групування |
| [data/model57/](data/model57/) | Незмінний підготовлений TRAIN/DEV корпус із контрольними сумами |
| [models/model57/](models/model57/) | Повний обраний адаптер і токенізатор; ваги зберігаються через Git LFS |
| [outputs/model57/](outputs/model57/) | Компактні збережені прогнози й звіти обраної моделі |
| [scripts/](scripts/) | Підготовка моделей, експорт, оцінювання та збирання source-комплекту |
| [tests/](tests/) | Перевірки контракту, даних, групування й навчальних сценаріїв |
| [docs/](docs/) | Опис моделі, експериментів і підготовки репозиторію |

## Ноутбуки

| № | Файл | Призначення |
| --- | --- | --- |
| 01 | [01_prepare_dataset.ipynb](notebooks/01_prepare_dataset.ipynb) | Перевірка корпусу, розподілу даних і довжини послідовностей |
| 02 | [02_train_model.ipynb](notebooks/02_train_model.ipynb) | Навчання нового кандидата та відновлення його checkpoint |
| 03 | [03_export_results_to_site.ipynb](notebooks/03_export_results_to_site.ipynb) | Аналіз відгуків каталогу й експорт для сайту |
| 04 | [04_use_model.ipynb](notebooks/04_use_model.ipynb) | Застосування обраної моделі до власного відгуку |
| 05 | [05_lora_fewshot_experiment.ipynb](notebooks/05_lora_fewshot_experiment.ipynb) | Порівняння прикладів у запиті без навчання |
| 06 | [06_train_fewshot_lora.ipynb](notebooks/06_train_fewshot_lora.ipynb) | Окреме навчання QLoRA з few-shot прикладами |

Усі ноутбуки збережені без execution outputs. Навчання, повторний експорт і GPU-експерименти вмикаються явно відповідними `RUN_*` параметрами. Для модельних сценаріїв потрібні окреме CUDA-середовище та модельні файли; одна лише папка вихідного коду їх не замінює.

## Моделі та залежності

- Магазин: `storefront/requirements.txt`.
- Inference: `requirements.txt` у середовищі із CUDA-сумісним PyTorch.
- Навчання: `requirements-training.txt`.
- Дослідницькі графіки й експерименти: `requirements-research.txt`.

Власний адаптер включений через **Git LFS** (126,06 МіБ), токенізатор і конфігурації — звичайними файлами. Перед клонуванням встановіть Git LFS, а в наявному checkout виконайте `git lfs pull`. Публічну базову Qwen і семантичну модель завантажують скрипти з фіксованих версій. Команди й перевірка хешів наведені в [описі моделі](docs/MODEL57.md).

Фоновий аналіз нових відгуків запускається окремим обробником; вебпроцес не завантажує PyTorch. Після підготовки моделей задайте `STOREFRONT_ANALYSIS_PYTHON` — шлях до Python модельного середовища — і `STOREFRONT_ANALYSIS_AUTOSTART=1`. Деталі — у [документації магазину](storefront/README.md).

## Дані та результати

Підготовлений корпус містить 977 навчальних і 60 валідаційних відгуків. Розмітка має AI-походження; DEV використовувався під час вибору моделі й не є незалежним людським тестом.

Первинний збережений звіт: Stable Joint F1 — **65,41%**, Fine Joint F1 — **48,75%**. Його можна відтворити на CPU без ваг і ML-бібліотек:

```bash
python scripts/evaluate_frozen.py
```

Окремі повторні few-shot досліди мають власні результати — див. [збережені експерименти](docs/experiments/README.md). Їх не слід змішувати з первинним frozen-звітом.

Загальний зірковий рейтинг покупців та аспектні бали обчислюються окремо. Відсутній або невдалий аналіз не вважається нейтральною оцінкою. Походження даних, зображень і моделей описане в [DATA_AND_ASSETS.md](docs/DATA_AND_ASSETS.md).

## Перевірки

```bash
python -m pip install -r storefront/requirements.txt
python -m unittest tests.test_workflow.DatasetTests tests.test_site_export tests.test_dynamic_categories tests.test_semantic_grouping tests.test_semantic_worker tests.test_fewshot_experiment
python scripts/evaluate_frozen.py
python storefront/manage.py check
python storefront/manage.py test store
python scripts/check_github_package.py
```

Ці команди не запускають навчання. Повні trainer-тести потребують модельного Python-середовища, а `tests.test_model57` додатково перевіряє локальні модельні файли. CPU-перевірки запускаються також у [GitHub Actions](.github/workflows/checks.yml).

## Підготовка до завантаження

```bash
python scripts/check_github_package.py
python scripts/build_source_package.py --destination ../Master_ABSA_GitHub
```

Друга команда необов’язкова: вона створює окрему чисту папку та ZIP з контрольними сумами. Для Git можна використовувати поточну робочу папку — `.gitignore` виключає локальні матеріали. Збирання не видаляє локальні файли й відмовляється перезаписувати вже наявний комплект.

Базові моделі, checkpoints, середовища, кеші, робоча база, документи диплома та графіки для записки виключені через `.gitignore`. Власний обраний адаптер включений. Інструкція щодо першого коміту через Git LFS — у [GITHUB_WORKFLOW.md](docs/GITHUB_WORKFLOW.md).
