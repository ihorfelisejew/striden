# Підготовка репозиторію та відтворення проєкту

## Що входить у комплект

Вихідний код, шість очищених ноутбуків, залежності, тести, конфігурації, підготовлений TRAIN/DEV корпус, frozen-прогнози, повний обраний QLoRA-адаптер із токенізатором, каталог магазину, готовий аналіз, ресурси інтерфейсу та підсумки експериментів. Файл адаптера 126,06 МіБ зберігається через Git LFS; правило вже задане у `.gitattributes`.

Публічні базові моделі, optimizer/checkpoints, середовища, SQLite, журнали, документи диплома, графіки для записки та їхні генератори залишаються поза Git. Локальні оригінали не видаляються. Для Qwen і семантичної моделі є завантаження з фіксованих версій.

## Чистий комплект

Із кореня робочого проєкту:

```powershell
python scripts/check_github_package.py
python scripts/build_source_package.py --destination ..\Master_ABSA_GitHub
```

Перевірка використовує тимчасовий Git-каталог і не створює `.git` у робочому проєкті. Вона перевіряє виключення, файли, розміри, LFS-правило адаптера, хеші всіх його файлів, чистоту ноутбуків, відомі формати ключів і локальні посилання. У CPU CI параметр `--allow-lfs-pointers` перевіряє точні SHA-256 і розмір LFS-покажчика без завантаження ваг.

Збирання необов’язкове: для Git достатньо поточної робочої папки та `.gitignore`. Експорт створює папку, ZIP і `SOURCE_MANIFEST.json` із розмірами та SHA-256, включаючи справжні байти адаптера. Наявний комплект не перезаписується.

## Перший коміт

Можна працювати безпосередньо в `D:\Khnu\Master_ABSA` або в чистому експорті. Окремий каталог для Git не потрібен. Перед додаванням файлів увімкніть LFS:

```powershell
cd D:\Khnu\Master_ABSA
git init -b main
git lfs install --local
git add .
git lfs ls-files
git status --short
git diff --cached --stat
git commit -m "Initial project release with trained adapter"
```

Для підготовленого порожнього віддаленого репозиторію підставте його адресу:

```powershell
git remote add origin https://github.com/USERNAME/REPOSITORY.git
git push -u origin main
```

У `git lfs ls-files` має бути `models/model57/adapter_model.safetensors`. Не застосовуйте `git add -f` до виключених кешів, БД або документів. ZIP — для передавання комплекту; на GitHub відправляють розпаковані файли через Git, а не ZIP через браузер.

GitHub блокує звичайні файли понад 100 МіБ, а браузерне додавання обмежене 25 МіБ. Адаптер поміщається у Git LFS (до 2 ГБ на файл у GitHub Free). Джерела: [ліміти звичайних файлів](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github), [Git LFS](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage).

## Запуск після завантаження

Магазин працює без моделей на готовому експорті. Порядок запуску — у [README](../README.md). Для нових власних відгуків аналіз можна ввімкнути після підготовки модельного середовища.

Основний дослідницький маршрут: `01_prepare_dataset.ipynb` → `02_train_model.ipynb` → `03_export_results_to_site.ipynb`; `04_use_model.ipynb` призначений для окремих відгуків. `05_lora_fewshot_experiment.ipynb` і `06_train_fewshot_lora.ipynb` — незалежні експерименти, які не замінюють обрані ваги автоматично.

У ноутбуці 06 `CONTROL_RUN=None` означає, що необов’язковий контрольний запуск ще не заданий. Після виконання ноутбука 05 можна підставити його каталог. Для відновлення власного експерименту використовуйте ту саму назву запуску й ті самі параметри; історичні локальні checkpoints не входять у новий checkout.

## Модельні файли

```powershell
# У CUDA-середовищі, зі встановленим сумісним PyTorch:
git lfs install
git lfs pull
python -m pip install -r requirements-research.txt
python scripts/download_base_model.py
python scripts/prepare_semantic_models.py --download
python -m absa check
```

Власний адаптер надходить із репозиторію через LFS. Публічні базові ваги завантажують скрипти, повторне навчання для запуску не потрібне. Деталі — у [MODEL57.md](MODEL57.md).

Для зручності зареєструйте модельне ядро Jupyter:

```powershell
python -m ipykernel install --user --name krm_library --display-name "ABSA (CUDA)"
```

Установка пакетів не запускає навчання. Під час підготовки цього source-комплекту GPU-експерименти не виконувалися.
