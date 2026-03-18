from __future__ import annotations

from pathlib import Path

import pandas as pd

from favorita.data import load_processed_frame
from favorita.metrics import metric_frame
from favorita.paths import ensure_directories
from favorita.validation import build_folds


def run_baselines(config: dict) -> tuple[Path, Path]:
    try:
        from statsforecast import StatsForecast
        from statsforecast.models import AutoETS, AutoTheta
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "statsforecast is required for train-baselines. Install requirements.txt first."
        ) from exc

    panel = load_processed_frame(config, "panel")
    folds = build_folds(config)
    metrics_dir = Path(config["paths"]["metrics_dir"])
    models_dir = Path(config["paths"]["models_dir"]) / "baselines"
    ensure_directories(metrics_dir, models_dir)

    metrics_parts: list[pd.DataFrame] = []
    prediction_parts: list[pd.DataFrame] = []

    for fold in folds:
        train_df = panel.loc[panel["ds"] <= fold.train_end, ["unique_id", "ds", "y"]].copy()
        actual = panel.loc[
            (panel["ds"] >= fold.valid_start) & (panel["ds"] <= fold.valid_end),
            ["unique_id", "ds", "y", "perishable"],
        ].copy()
        forecasts = _manual_baselines(train_df=train_df, actual_df=actual)
        stable_ids = _stable_auto_ids(train_df)
        auto_train = train_df[train_df["unique_id"].isin(stable_ids)].copy()
        if not auto_train.empty:
            sf = StatsForecast(
                models=[AutoTheta(season_length=7), AutoETS(season_length=7)],
                freq="D",
                n_jobs=1,
            )
            auto_forecasts = sf.forecast(df=auto_train, h=fold.horizon)
            forecasts = forecasts.merge(auto_forecasts, on=["unique_id", "ds"], how="left")
        else:
            forecasts["AutoTheta"] = forecasts["Naive"]
            forecasts["AutoETS"] = forecasts["Naive"]

        forecasts["AutoTheta"] = forecasts["AutoTheta"].fillna(forecasts["Naive"])
        forecasts["AutoETS"] = forecasts["AutoETS"].fillna(forecasts["Naive"])
        merged = actual.merge(forecasts, on=["unique_id", "ds"], how="left")
        merged["fold_id"] = fold.fold_id
        prediction_parts.append(merged)
        for model_name in ["Naive", "SeasonalNaive", "AutoTheta", "AutoETS"]:
            metrics_parts.append(
                metric_frame(
                    model_name=model_name,
                    fold_id=fold.fold_id,
                    y_true=merged["y"],
                    y_pred=merged[model_name].fillna(0.0),
                    perishable=merged["perishable"],
                )
            )

    metrics = pd.concat(metrics_parts, ignore_index=True)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    metrics_path = metrics_dir / "baselines_metrics.csv"
    predictions_path = models_dir / "cv_predictions.parquet"
    metrics.to_csv(metrics_path, index=False)
    predictions.to_parquet(predictions_path, index=False)
    return metrics_path, predictions_path


def _manual_baselines(train_df: pd.DataFrame, actual_df: pd.DataFrame) -> pd.DataFrame:
    train_sorted = train_df.sort_values(["unique_id", "ds"]).copy()
    last_value = (
        train_sorted.groupby("unique_id", as_index=False)["y"]
        .last()
        .rename(columns={"y": "Naive"})
    )
    last_week = train_sorted[
        train_sorted["ds"] > (train_sorted["ds"].max() - pd.Timedelta(days=7))
    ].copy()
    last_week["dow"] = last_week["ds"].dt.dayofweek
    seasonal = (
        last_week.sort_values(["unique_id", "ds"])
        .drop_duplicates(["unique_id", "dow"], keep="last")[["unique_id", "dow", "y"]]
        .rename(columns={"y": "SeasonalNaive"})
    )
    base = actual_df[["unique_id", "ds"]].copy()
    base["dow"] = base["ds"].dt.dayofweek
    base = base.merge(last_value, on="unique_id", how="left")
    base = base.merge(seasonal, on=["unique_id", "dow"], how="left")
    base["Naive"] = base["Naive"].fillna(0.0)
    base["SeasonalNaive"] = base["SeasonalNaive"].fillna(base["Naive"])
    return base.drop(columns=["dow"])


def _stable_auto_ids(train_df: pd.DataFrame) -> set[str]:
    stats = train_df.groupby("unique_id")["y"].agg(["size", "nunique"])
    stable = stats[(stats["size"] >= 28) & (stats["nunique"] > 1)].index
    return set(stable)
