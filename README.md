# HW3 Favorita

Проект по временным рядам для задания HW3.  
Здесь реализовано прогнозирование продаж на датасете `Corporacion Favorita Grocery Sales Forecasting` с использованием бейзлайнов, `CatBoost`, `NHITS`, rolling-origin валидации и финальной `submission.csv`.

## Как запустить

Сначала нужно поднять окружение:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
export PYTHONPATH=src
```

Также должен быть авторизован `kaggle` CLI через `~/.kaggle/kaggle.json` или `~/.kaggle/access_token`.

Дальше полный запуск:

```bash
python -m favorita.cli --config configs/base.yaml download
python -m favorita.cli --config configs/base.yaml prepare
python -m favorita.cli --config configs/research.yaml build-research-subset --full-config configs/base.yaml
python -m favorita.cli --config configs/research.yaml train-baselines
python -m favorita.cli --config configs/research.yaml train-catboost
python -m favorita.cli --config configs/research.yaml train-nhits
python -m favorita.cli --config configs/research.yaml evaluate
python -m favorita.cli --config configs/base.yaml build-hybrid-submission --subset-predictions results/research/models/blend/final_predictions.parquet
python -m favorita.cli --config configs/research.yaml build-report --full-config configs/base.yaml
```
