# Breast Cancer Diagnostic ML Pipeline (Linux / WSL 2)

Воспроизводимый ML-проект для бинарной классификации новообразований молочной железы (датасет UCI Wisconsin Breast Cancer Diagnostic, 569 записей, 10 базовых морфологических признаков).

## Требования

- Linux (проверено в Ubuntu 26.04 LTS под WSL 2)
- Git >= 2.30
- Python >= 3.14 (согласно `requires-python` в `pyproject.toml`)
- [uv](https://docs.astral.sh/uv/) (менеджер пакетов и окружений)

## Структура проекта

- `bc_lab/` — исходный код: экспорт и проверка датасета (`prepare_data.py`), обучение (`train.py`), автономный JSON-инференс (`predict.py`).
- `configs/baseline.json` — конфигурация модели, гиперпараметров и списка признаков.
- `scripts/run.sh` — параметризованный Bash-скрипт запуска обучения и валидации.
- `data/`, `models/`, `results/` — датасет CSV, сериализованная модель `model.json`, метрики `metrics.json` и контрольное предсказание `sample_prediction.json`.
- `pyproject.toml`, `uv.lock` — описание окружения и зафиксированные версии зависимостей.

## Воспроизведение в Linux (WSL Ubuntu)

1. Синхронизировать окружение по lock-файлу:

```bash
uv sync --locked
```

2. Подготовить CSV-файл датасета и вывести его контрольную сумму SHA-256. Для проверки совпадения двух выгрузок сравните их суммы:

```bash
uv run --locked python -m bc_lab.prepare_data
```

3. Запустить обучение через Bash-скрипт (аргументы: путь к CSV, seed, выходной каталог результатов):

```bash
bash scripts/run.sh data/breast_cancer.csv 42 results/baseline
```

4. Проверить созданные артефакты и обработку некорректного параметра `seed`:

```bash
ls models/baseline results/baseline
bash scripts/run.sh data/breast_cancer.csv -1 results/invalid || true
```

## Запуск из Windows (PowerShell + WSL 2)

Запускайте команду из каталога репозитория в PowerShell. Сценарий удаляет прежнюю копию `~/breast-cancer-ml` в Ubuntu вместе с её локальными изменениями и результатами, затем клонирует тег `task1`. Перед повторным запуском сохраните нужные файлы в другом каталоге.

```powershell
.\run-wsl.ps1
```
