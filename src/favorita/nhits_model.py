from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from favorita.data import load_processed_frame
from favorita.features import nhits_feature_frames
from favorita.metrics import metric_frame
from favorita.paths import ensure_directories
from favorita.validation import build_folds


def _fit_predict_nhits(
    train_df: pd.DataFrame,
    future_df: pd.DataFrame,
    static_df: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    try:
        from neuralforecast import NeuralForecast
        from neuralforecast.models import NHITS
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "neuralforecast and torch are required for train-nhits. Install requirements.txt first."
        ) from exc

    model = NHITS(
        h=int(config["forecast_horizon"]),
        input_size=int(config["nhits"]["input_size"]),
        max_steps=int(config["nhits"]["max_steps"]),
        early_stop_patience_steps=int(config["nhits"]["early_stop_patience_steps"]),
        batch_size=int(config["nhits"]["batch_size"]),
        scaler_type=str(config["nhits"]["scaler_type"]),
        futr_exog_list=list(config["nhits"]["futr_exog"]),
        stat_exog_list=list(config["nhits"]["stat_exog"]),
    )
    nf = NeuralForecast(models=[model], freq="D")
    nf.fit(df=train_df, static_df=static_df, val_size=int(config["forecast_horizon"]))
    preds = nf.predict(
        futr_df=future_df[["unique_id", "ds"] + list(config["nhits"]["futr_exog"])],
        static_df=static_df,
    )
    pred_col = [col for col in preds.columns if col not in {"unique_id", "ds"}][0]
    preds = preds.rename(columns={pred_col: "prediction"})
    preds["prediction"] = np.expm1(preds["prediction"]).clip(lower=0.0)
    return preds


def run_nhits(config: dict, run_final: bool = True) -> dict[str, Path]:
    panel = load_processed_frame(config, "panel")
    future = load_processed_frame(config, "future")
    folds = build_folds(config)

    metrics_dir = Path(config["paths"]["metrics_dir"])
    model_dir = Path(config["paths"]["models_dir"]) / "nhits"
    ensure_directories(metrics_dir, model_dir)

    metrics_parts: list[pd.DataFrame] = []
    cv_parts: list[pd.DataFrame] = []

    for fold in folds:
        valid_slice = panel.loc[
            (panel["ds"] >= fold.valid_start) & (panel["ds"] <= fold.valid_end)
        ].copy()
        train_df, future_df, static_df = nhits_feature_frames(
            panel=panel,
            future=valid_slice,
            fold=fold,
            config=config,
        )
        preds = _fit_predict_nhits(train_df=train_df, future_df=future_df, static_df=static_df, config=config)
        merged = future_df[["unique_id", "ds", "y", "perishable"]].merge(
            preds, on=["unique_id", "ds"], how="left"
        )
        merged["fold_id"] = fold.fold_id
        cv_parts.append(merged.rename(columns={"ds": "target_ds", "y": "actual_y"}))
        metrics_parts.append(
            metric_frame(
                model_name="NHITS",
                fold_id=fold.fold_id,
                y_true=merged["y"],
                y_pred=merged["prediction"].fillna(0.0),
                perishable=merged["perishable"],
            )
        )

    metrics = pd.concat(metrics_parts, ignore_index=True)
    cv_predictions = pd.concat(cv_parts, ignore_index=True)
    metrics_path = metrics_dir / "nhits_metrics.csv"
    predictions_path = model_dir / "cv_predictions.parquet"
    metrics.to_csv(metrics_path, index=False)
    cv_predictions.to_parquet(predictions_path, index=False)

    outputs: dict[str, Path] = {"metrics": metrics_path, "cv_predictions": predictions_path}

    if run_final:
        train_df, future_df, static_df = nhits_feature_frames(
            panel=panel,
            future=future,
            fold=None,
            config=config,
        )
        preds = _fit_predict_nhits(train_df=train_df, future_df=future_df, static_df=static_df, config=config)
        final_predictions = future_df[["unique_id", "ds", "id"]].merge(
            preds, on=["unique_id", "ds"], how="left"
        )
        final_predictions = final_predictions.rename(columns={"ds": "target_ds"})
        final_predictions_path = model_dir / "final_predictions.parquet"
        final_predictions.to_parquet(final_predictions_path, index=False)
        outputs["final_predictions"] = final_predictions_path

    return outputs
